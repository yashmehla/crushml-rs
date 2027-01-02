//! Pure-Rust `.onnx` weight reader and `FP16` / `INT8` QDQ rewriter.
//!
//! Only the protobuf fields needed to find and replace initializers are decoded.
//! Every other field is copied byte for byte. The input is treated as untrusted:
//! lengths, shapes and element counts are checked before any data is read.
//!
//! Rewritten weights keep their original name, now produced by a node placed at
//! the start of the graph, so the model's inputs, outputs and operators are unchanged:
//!
//! * `FP16`: a `FLOAT16` initializer followed by `Cast`.
//! * `INT8`: an `INT8` initializer followed by `DequantizeLinear` (weight-only QDQ,
//!   symmetric, zero point 0). Activations are not quantized.
//!
//! A weight is rewritten only if it is a finite `FLOAT` or `FLOAT16` initializer of
//! rank 2 or higher that is not also a graph input. Biases, scalars and other
//! constants keep their exact values.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use half::f16;

use crate::quantize::{dequantize_fp16_bytes, quantize_fp16_bytes, quantize_int8_symmetric};
use crate::safetensors::{DType, TensorData};

/// `TensorProto.DataType` of a 32-bit float tensor.
pub const FLOAT: i32 = 1;
/// `TensorProto.DataType` of a signed 8-bit tensor.
pub const INT8: i32 = 3;
/// `TensorProto.DataType` of a 16-bit float tensor.
pub const FLOAT16: i32 = 10;

/// Protobuf messages cannot exceed 2 GiB.
const MAX_MODEL_BYTES: u64 = 1 << 31;

/// Output precision of [`quantize_model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Half-precision weights cast back to their original type.
    Fp16,
    /// One `INT8` scale per tensor (opset 10 or newer).
    Int8Tensor,
    /// One `INT8` scale per slice along axis 0 (opset 13 or newer).
    Int8Channel,
}

/// A graph initializer.
#[derive(Debug, Clone)]
pub struct Initializer {
    pub name: String,
    /// `TensorProto.DataType`.
    pub data_type: i32,
    pub dims: Vec<usize>,
    /// Decoded values of `FLOAT` and `FLOAT16` tensors, `None` for other types.
    pub values: Option<Vec<f32>>,
    /// Whether [`quantize_model`] may rewrite this tensor.
    pub quantizable: bool,
}

/// A tensor as the model's operators see it, see [`read_tensors`].
#[derive(Debug, Clone)]
pub struct ModelTensor {
    pub name: String,
    /// Type of the stored data, for example `I8` for a weight read through
    /// `DequantizeLinear`.
    pub stored_type: &'static str,
    /// Stored data size. For a quantized weight this includes scale and zero point.
    pub stored_bytes: usize,
    pub dims: Vec<usize>,
    pub data: ModelTensorData,
}

/// Contents of a [`ModelTensor`].
#[derive(Debug, Clone)]
pub enum ModelTensorData {
    /// Stored values, or the decoded `F32` values of a quantized weight.
    Values(TensorData),
    /// Encoded data of a type without numeric support, such as `STRING` or `INT4`.
    Opaque(Vec<u8>),
}

// ---------------------------------------------------------------- wire format

#[derive(Clone, Copy)]
enum Value<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
    Fixed64,
}

#[derive(Clone, Copy)]
struct Field<'a> {
    number: u64,
    value: Value<'a>,
    /// The encoded field including its tag, for copying unchanged.
    raw: &'a [u8],
}

fn malformed(what: &str) -> String {
    format!("Malformed ONNX protobuf: {what}")
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut out = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *buf.get(*pos).ok_or_else(|| malformed("truncated varint"))?;
        *pos += 1;
        if shift == 63 && byte > 1 {
            break;
        }
        out |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(out);
        }
    }
    Err(malformed("varint overflows 64 bits"))
}

fn take<'a>(buf: &'a [u8], pos: &mut usize, len: u64) -> Result<&'a [u8], String> {
    let end = usize::try_from(len)
        .ok()
        .and_then(|len| pos.checked_add(len))
        .filter(|&end| end <= buf.len())
        .ok_or_else(|| malformed("field length exceeds the message"))?;
    let out = &buf[*pos..end];
    *pos = end;
    Ok(out)
}

fn parse(buf: &[u8]) -> Result<Vec<Field<'_>>, String> {
    let mut fields = Vec::new();
    let mut pos = 0;
    while pos < buf.len() {
        let start = pos;
        let tag = read_varint(buf, &mut pos)?;
        let number = tag >> 3;
        if number == 0 {
            return Err(malformed("field number 0"));
        }
        let value = match tag & 7 {
            0 => Value::Varint(read_varint(buf, &mut pos)?),
            1 => {
                take(buf, &mut pos, 8)?;
                Value::Fixed64
            }
            2 => {
                let len = read_varint(buf, &mut pos)?;
                Value::Bytes(take(buf, &mut pos, len)?)
            }
            5 => {
                let b = take(buf, &mut pos, 4)?;
                Value::Fixed32([b[0], b[1], b[2], b[3]])
            }
            _ => return Err(malformed("unsupported wire type")),
        };
        fields.push(Field {
            number,
            value,
            raw: &buf[start..pos],
        });
    }
    Ok(fields)
}

impl<'a> Field<'a> {
    fn bytes(&self) -> Result<&'a [u8], String> {
        match self.value {
            Value::Bytes(b) => Ok(b),
            _ => Err(malformed("expected a length-delimited field")),
        }
    }

    fn string(&self) -> Result<&'a str, String> {
        std::str::from_utf8(self.bytes()?).map_err(|_| malformed("name is not UTF-8"))
    }

    fn varint(&self) -> Result<u64, String> {
        match self.value {
            Value::Varint(v) => Ok(v),
            _ => Err(malformed("expected a varint field")),
        }
    }
}

/// Append the values of a repeated varint field, packed or not.
fn push_varints(field: &Field, out: &mut Vec<u64>) -> Result<(), String> {
    match field.value {
        Value::Varint(v) => out.push(v),
        Value::Bytes(b) => {
            let mut pos = 0;
            while pos < b.len() {
                out.push(read_varint(b, &mut pos)?);
            }
        }
        _ => return Err(malformed("expected integers")),
    }
    Ok(())
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_uint(out: &mut Vec<u8>, number: u64, v: u64) {
    put_varint(out, number << 3);
    put_varint(out, v);
}

fn put_bytes(out: &mut Vec<u8>, number: u64, bytes: &[u8]) {
    put_varint(out, number << 3 | 2);
    put_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

// --------------------------------------------------------------- ONNX messages

struct Tensor<'a> {
    name: &'a str,
    data_type: i32,
    dims: Vec<usize>,
    count: usize,
    raw_data: Option<&'a [u8]>,
    fields: Vec<Field<'a>>,
}

fn parse_tensor(buf: &[u8]) -> Result<Tensor<'_>, String> {
    let fields = parse(buf)?;
    let (mut name, mut data_type, mut raw_data) = ("", 0, None);
    let mut dims = Vec::new();
    let mut external = false;
    for f in &fields {
        match f.number {
            1 => push_varints(f, &mut dims)?,
            2 => data_type = i32::try_from(f.varint()?).map_err(|_| malformed("data_type"))?,
            8 => name = f.string()?,
            9 => raw_data = Some(f.bytes()?),
            13 => external = true,
            14 => external |= f.varint()? != 0,
            _ => {}
        }
    }
    if external {
        return Err(format!(
            "Tensor '{name}' stores its data in an external file, which is not supported"
        ));
    }
    let mut count = 1usize;
    let dims = dims
        .into_iter()
        .map(|d| {
            // A negative int64 arrives as a varint above i64::MAX.
            let d = usize::try_from(d)
                .ok()
                .filter(|_| d <= i64::MAX as u64)
                .ok_or_else(|| format!("Tensor '{name}' has an invalid dimension"))?;
            count = count
                .checked_mul(d)
                .ok_or_else(|| format!("Tensor '{name}' has too many elements"))?;
            Ok(d)
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Tensor {
        name,
        data_type,
        dims,
        count,
        raw_data,
        fields,
    })
}

impl Tensor<'_> {
    fn wrong_size(&self) -> String {
        format!("Tensor '{}' data does not match its shape", self.name)
    }

    fn fixed_raw(&self, raw: &[u8], width: usize) -> Result<(), String> {
        if self.count.checked_mul(width) != Some(raw.len()) {
            return Err(self.wrong_size());
        }
        Ok(())
    }

    /// Values of a `FLOAT` or `FLOAT16` tensor.
    fn floats(&self) -> Result<Vec<f32>, String> {
        let le_f32 = |c: &[u8]| f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let values = match (self.data_type, self.raw_data) {
            (FLOAT, Some(raw)) => {
                self.fixed_raw(raw, 4)?;
                raw.chunks_exact(4).map(le_f32).collect()
            }
            (FLOAT16, Some(raw)) => {
                self.fixed_raw(raw, 2)?;
                dequantize_fp16_bytes(raw)
            }
            (FLOAT, None) => {
                let mut out = Vec::new();
                for f in self.fields.iter().filter(|f| f.number == 4) {
                    match f.value {
                        Value::Fixed32(b) => out.push(f32::from_le_bytes(b)),
                        Value::Bytes(b) if b.len() % 4 == 0 => {
                            out.extend(b.chunks_exact(4).map(le_f32))
                        }
                        _ => return Err(malformed("float_data")),
                    }
                }
                out
            }
            (FLOAT16, None) => {
                let mut bits = Vec::new();
                for f in self.fields.iter().filter(|f| f.number == 5) {
                    push_varints(f, &mut bits)?;
                }
                bits.into_iter()
                    .map(|b| f16::from_bits(b as u16).to_f32())
                    .collect()
            }
            _ => return Err(format!("Tensor '{}' is not FLOAT or FLOAT16", self.name)),
        };
        if values.len() != self.count {
            return Err(self.wrong_size());
        }
        Ok(values)
    }

    /// Little-endian values, or `None` if [`DType`] has no such type.
    fn to_tensor_data(&self) -> Result<Option<TensorData>, String> {
        // The typed field that holds the values if there is no raw_data.
        let (dtype, field) = match self.data_type {
            FLOAT => (DType::F32, 4),
            2 => (DType::U8, 5),
            INT8 => (DType::I8, 5),
            4 => (DType::U16, 5),
            5 => (DType::I16, 5),
            6 => (DType::I32, 5),
            7 => (DType::I64, 7),
            9 => (DType::BOOL, 5),
            FLOAT16 => (DType::F16, 5),
            11 => (DType::F64, 10),
            12 => (DType::U32, 11),
            13 => (DType::U64, 11),
            16 => (DType::BF16, 5),
            17 => (DType::F8E4M3, 5),
            19 => (DType::F8E5M2, 5),
            _ => return Ok(None),
        };
        let width = dtype.size_bytes();
        let mut raw = Vec::new();
        if let Some(data) = self.raw_data {
            raw.extend_from_slice(data);
        } else {
            let mut ints = Vec::new();
            for f in self.fields.iter().filter(|f| f.number == field) {
                match (field, f.value) {
                    // float_data and double_data are already little-endian.
                    (4, Value::Fixed32(b)) => raw.extend_from_slice(&b),
                    (4 | 10, Value::Bytes(b)) => raw.extend_from_slice(b),
                    (4 | 10, _) => return Err(malformed("tensor data")),
                    _ => push_varints(f, &mut ints)?,
                }
            }
            for v in ints {
                raw.extend_from_slice(&v.to_le_bytes()[..width]);
            }
        }
        self.fixed_raw(&raw, width)?;
        Ok(Some(TensorData {
            name: self.name.to_string(),
            dtype,
            shape: self.dims.clone(),
            raw,
        }))
    }

    /// The encoded data, without name, type, shape and documentation.
    fn encoded_data(&self) -> Vec<u8> {
        self.fields
            .iter()
            .filter(|f| !matches!(f.number, 1 | 2 | 8 | 12 | 14 | 16))
            .flat_map(|f| f.raw)
            .copied()
            .collect()
    }

    fn int8s(&self) -> Result<Vec<i8>, String> {
        let raw = self.raw_data.ok_or_else(|| self.wrong_size())?;
        self.fixed_raw(raw, 1)?;
        Ok(raw.iter().map(|&b| b as i8).collect())
    }
}

struct Model<'a> {
    fields: Vec<Field<'a>>,
    graph: Vec<Field<'a>>,
    ir_version: u64,
    /// Version of the default `ai.onnx` operator set, 0 if not imported.
    opset: u64,
}

fn parse_model(bytes: &[u8]) -> Result<Model<'_>, String> {
    let fields = parse(bytes)?;
    let (mut graph, mut ir_version, mut opset) = (None, 0, 0);
    for f in &fields {
        match f.number {
            1 => ir_version = f.varint()?,
            7 if graph.replace(f.bytes()?).is_some() => return Err(malformed("two graphs")),
            8 => {
                let (mut domain, mut version) = ("", 0);
                for s in parse(f.bytes()?)? {
                    match s.number {
                        1 => domain = s.string()?,
                        2 => version = s.varint()?,
                        _ => {}
                    }
                }
                if domain.is_empty() || domain == "ai.onnx" {
                    opset = version;
                }
            }
            _ => {}
        }
    }
    let graph = parse(graph.ok_or_else(|| "Not an ONNX model: it has no graph".to_string())?)?;
    Ok(Model {
        fields,
        graph,
        ir_version,
        opset,
    })
}

/// Read the `name` (field `number`) of each submessage.
fn name_of(buf: &[u8], number: u64) -> Result<&str, String> {
    let mut name = "";
    for f in parse(buf)? {
        if f.number == number {
            name = f.string()?;
        }
    }
    Ok(name)
}

/// Names of the graph inputs (field 11).
fn graph_inputs<'a>(graph: &[Field<'a>]) -> Result<HashSet<&'a str>, String> {
    graph
        .iter()
        .filter(|f| f.number == 11)
        .map(|f| name_of(f.bytes()?, 1))
        .collect()
}

fn initializer_tensors<'a>(graph: &[Field<'a>]) -> Result<Vec<Tensor<'a>>, String> {
    let mut seen = HashSet::new();
    graph
        .iter()
        .filter(|f| f.number == 5)
        .map(|f| {
            let t = parse_tensor(f.bytes()?)?;
            if !seen.insert(t.name) {
                return Err(format!("Duplicate initializer '{}'", t.name));
            }
            Ok(t)
        })
        .collect()
}

fn is_quantizable(t: &Tensor, values: &[f32], inputs: &HashSet<&str>) -> bool {
    t.dims.len() >= 2
        && !values.is_empty()
        && values.iter().all(|v| v.is_finite())
        && !inputs.contains(t.name)
}

// ------------------------------------------------------------------ public API

/// Read a model file, rejecting anything that is not a regular file of at most 2 GiB.
pub fn read_model_file(path: &Path) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    if !meta.is_file() || meta.len() > MAX_MODEL_BYTES {
        return Err(format!(
            "{} is not a regular file of at most 2 GiB",
            path.display()
        ));
    }
    fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))
}

/// Decode the initializers of the main graph. Subgraphs, sparse initializers and
/// `Constant` nodes are not listed.
pub fn read_initializers(model: &[u8]) -> Result<Vec<Initializer>, String> {
    let model = parse_model(model)?;
    let inputs = graph_inputs(&model.graph)?;
    initializer_tensors(&model.graph)?
        .into_iter()
        .map(|t| {
            let values = match t.data_type {
                FLOAT | FLOAT16 => Some(t.floats()?),
                _ => None,
            };
            let quantizable = values
                .as_deref()
                .is_some_and(|v| is_quantizable(&t, v, &inputs));
            Ok(Initializer {
                name: t.name.to_string(),
                data_type: t.data_type,
                dims: t.dims,
                values,
                quantizable,
            })
        })
        .collect()
}

/// A float tensor computed from initializers only.
struct Decoded<'a> {
    values: Vec<f32>,
    dims: Vec<usize>,
    /// The initializers it is stored in, data first.
    sources: Vec<&'a str>,
}

struct DecodedGraph<'a> {
    tensors: BTreeMap<&'a str, Decoded<'a>>,
    /// How often a name is read by the nodes that were decoded.
    reads: HashMap<&'a str, usize>,
}

/// Collect the float initializers and follow them through `Cast` to a float type
/// and `INT8` `DequantizeLinear`.
fn decode_graph<'a>(
    model_len: usize,
    graph: &[Field<'a>],
    initializers: &[Tensor<'a>],
) -> Result<DecodedGraph<'a>, String> {
    let by_name: BTreeMap<&str, &Tensor> = initializers.iter().map(|t| (t.name, t)).collect();
    let mut out = BTreeMap::new();
    let mut reads = HashMap::new();
    for t in initializers {
        if matches!(t.data_type, FLOAT | FLOAT16) {
            let decoded = Decoded {
                values: t.floats()?,
                dims: t.dims.clone(),
                sources: vec![t.name],
            };
            out.insert(t.name, decoded);
        }
    }

    // Nodes can share one initializer, so bound what a small file can expand into.
    let mut budget = model_len.saturating_mul(4);
    let mut spend = |values: usize| {
        budget = budget
            .checked_sub(values)
            .ok_or_else(|| "Decoded weights are far larger than the model".to_string())?;
        Ok::<(), String>(())
    };

    // Outputs of a DequantizeLinear, which may feed the Cast after it.
    for f in graph.iter().filter(|f| f.number == 1) {
        let (mut inputs, mut output, mut op) = (Vec::new(), "", "");
        let (mut axis, mut to) = (1, 0);
        for n in parse(f.bytes()?)? {
            match n.number {
                1 => inputs.push(n.string()?),
                2 => output = n.string()?,
                4 => op = n.string()?,
                5 => {
                    let (mut key, mut int) = ("", 0);
                    for a in parse(n.bytes()?)? {
                        match a.number {
                            1 => key = a.string()?,
                            3 => int = a.varint()?,
                            _ => {}
                        }
                    }
                    match key {
                        "axis" => axis = int,
                        "to" => to = int,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        let Some(&first) = inputs.first() else {
            continue;
        };
        let decoded = if op == "Cast" {
            let Some(source) = out.get(first) else {
                continue;
            };
            if to != FLOAT as u64 && to != FLOAT16 as u64 {
                continue;
            }
            spend(source.values.len())?;
            let mut values = source.values.clone();
            if to == FLOAT16 as u64 {
                for v in &mut values {
                    *v = f16::from_f32(*v).to_f32();
                }
            }
            Decoded {
                values,
                dims: source.dims.clone(),
                sources: source.sources.clone(),
            }
        } else if op == "DequantizeLinear" {
            let (Some(q), Some(scale)) = (
                by_name.get(first),
                inputs.get(1).and_then(|n| by_name.get(n)),
            ) else {
                continue;
            };
            if q.data_type != INT8 || (!scale.dims.is_empty() && axis != 0) {
                continue;
            }
            let data = q.int8s()?;
            let scales = scale.floats()?;
            let per_slice = if scale.dims.is_empty() {
                data.len()
            } else if q.dims.first() == Some(&scales.len()) && !scales.is_empty() {
                data.len() / scales.len()
            } else {
                return Err(format!("Scale of '{first}' does not match its shape"));
            };
            let zero = match inputs.get(2).and_then(|n| by_name.get(n)) {
                Some(z) => z.int8s()?,
                None => vec![0],
            };
            if zero.iter().any(|&z| z != 0) {
                continue;
            }
            spend(data.len())?;
            let values = data
                .iter()
                .enumerate()
                .map(|(i, &v)| f32::from(v) * scales[i / per_slice.max(1)])
                .collect();
            Decoded {
                values,
                dims: q.dims.clone(),
                sources: inputs
                    .iter()
                    .copied()
                    .filter(|n| by_name.contains_key(n))
                    .collect(),
            }
        } else {
            continue;
        };
        out.insert(output, decoded);
        for input in inputs {
            *reads.entry(input).or_insert(0) += 1;
        }
    }
    Ok(DecodedGraph {
        tensors: out,
        reads,
    })
}

/// The float weights a model computes with, by name: `FLOAT`/`FLOAT16` initializers,
/// plus initializers read through `Cast` or an `INT8` `DequantizeLinear` with a
/// scalar scale or `axis = 0`. This covers everything [`quantize_model`] writes.
pub fn read_weights(model: &[u8]) -> Result<BTreeMap<String, Vec<f32>>, String> {
    let model_len = model.len();
    let model = parse_model(model)?;
    let tensors = initializer_tensors(&model.graph)?;
    let decoded = decode_graph(model_len, &model.graph, &tensors)?;
    Ok(decoded
        .tensors
        .into_iter()
        .map(|(name, t)| (name.to_string(), t.values))
        .collect())
}

/// Name of a `TensorProto.DataType`, as in `.safetensors` files where both have it.
fn type_name(data_type: i32) -> &'static str {
    match data_type {
        FLOAT => "F32",
        2 => "U8",
        INT8 => "I8",
        4 => "U16",
        5 => "I16",
        6 => "I32",
        7 => "I64",
        8 => "STRING",
        9 => "BOOL",
        FLOAT16 => "F16",
        11 => "F64",
        12 => "U32",
        13 => "U64",
        14 => "C64",
        15 => "C128",
        16 => "BF16",
        17 => "F8_E4M3",
        18 => "F8_E4M3FNUZ",
        19 => "F8_E5M2",
        20 => "F8_E5M2FNUZ",
        21 => "U4",
        22 => "I4",
        23 => "F4_E2M1",
        _ => "UNKNOWN",
    }
}

/// List the initializers of the main graph under the names the operators use.
///
/// A weight stored by [`quantize_model`] appears once, under its original name and
/// with its decoded values. The initializers behind it are left out, unless another
/// node reads them as well. Subgraphs, sparse initializers and `Constant` nodes are
/// not listed.
pub fn read_tensors(model: &[u8]) -> Result<Vec<ModelTensor>, String> {
    let model_len = model.len();
    let model = parse_model(model)?;
    let initializers = initializer_tensors(&model.graph)?;
    let DecodedGraph { tensors, reads } = decode_graph(model_len, &model.graph, &initializers)?;

    let mut all_reads: HashMap<&str, usize> = HashMap::new();
    for f in &model.graph {
        match f.number {
            1 => {
                for n in parse(f.bytes()?)?.iter().filter(|n| n.number == 1) {
                    *all_reads.entry(n.string()?).or_insert(0) += 1;
                }
            }
            12 => *all_reads.entry(name_of(f.bytes()?, 1)?).or_insert(0) += 1,
            _ => {}
        }
    }
    let only_decoded = |name: &str| {
        reads
            .get(name)
            .is_some_and(|n| all_reads.get(name) == Some(n))
    };

    let mut by_name = BTreeMap::new();
    for t in &initializers {
        let data = t.to_tensor_data()?;
        let encoded = if data.is_none() {
            t.encoded_data()
        } else {
            Vec::new()
        };
        let stored_bytes = data.as_ref().map_or(encoded.len(), |d| d.raw.len());
        by_name.insert(
            t.name,
            ModelTensor {
                name: t.name.to_string(),
                stored_type: type_name(t.data_type),
                stored_bytes,
                dims: t.dims.clone(),
                data: data.map_or(ModelTensorData::Opaque(encoded), ModelTensorData::Values),
            },
        );
    }

    let mut out = Vec::new();
    for (name, t) in tensors {
        if only_decoded(name) || by_name.contains_key(name) {
            continue;
        }
        let stored: Vec<&ModelTensor> = t.sources.iter().filter_map(|s| by_name.get(s)).collect();
        out.push(ModelTensor {
            name: name.to_string(),
            stored_type: stored.first().map_or("UNKNOWN", |s| s.stored_type),
            stored_bytes: stored.iter().map(|s| s.stored_bytes).sum(),
            data: ModelTensorData::Values(TensorData::from_f32(name, t.dims.clone(), &t.values)),
            dims: t.dims,
        });
    }
    out.extend(
        by_name
            .into_iter()
            .filter(|(name, _)| !only_decoded(name))
            .map(|(_, t)| t),
    );
    Ok(out)
}

/// A name not used anywhere in the main graph.
fn fresh_name(used: &mut HashSet<String>, base: &str, suffix: &str) -> String {
    let mut name = format!("{base}__{suffix}");
    let mut n = 1;
    while !used.insert(name.clone()) {
        name = format!("{base}__{suffix}_{n}");
        n += 1;
    }
    name
}

fn used_names(graph: &[Field]) -> Result<HashSet<String>, String> {
    let mut used = HashSet::new();
    for f in graph {
        match f.number {
            // Node inputs, outputs and name.
            1 => {
                for n in parse(f.bytes()?)? {
                    if matches!(n.number, 1..=3) {
                        used.insert(n.string()?.to_string());
                    }
                }
            }
            5 => {
                used.insert(name_of(f.bytes()?, 8)?.to_string());
            }
            11..=13 => {
                used.insert(name_of(f.bytes()?, 1)?.to_string());
            }
            _ => {}
        }
    }
    Ok(used)
}

fn tensor_proto(name: &str, data_type: i32, dims: &[usize], raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + name.len() + 32);
    for &d in dims {
        put_uint(&mut out, 1, d as u64);
    }
    put_uint(&mut out, 2, data_type as u64);
    put_bytes(&mut out, 8, name.as_bytes());
    put_bytes(&mut out, 9, raw);
    out
}

/// A `NodeProto` with at most one integer attribute.
fn node_proto(
    op: &str,
    name: &str,
    inputs: &[&str],
    output: &str,
    attr: Option<(&str, u64)>,
) -> Vec<u8> {
    let mut out = Vec::new();
    for input in inputs {
        put_bytes(&mut out, 1, input.as_bytes());
    }
    put_bytes(&mut out, 2, output.as_bytes());
    put_bytes(&mut out, 3, name.as_bytes());
    put_bytes(&mut out, 4, op.as_bytes());
    if let Some((key, value)) = attr {
        let mut a = Vec::new();
        put_bytes(&mut a, 1, key.as_bytes());
        put_uint(&mut a, 3, value);
        put_uint(&mut a, 20, 2); // AttributeProto.AttributeType.INT
        put_bytes(&mut out, 5, &a);
    }
    out
}

/// Rewrite the quantizable weights of a model and return the new model's bytes.
///
/// `FP16` leaves tensors that are already `FLOAT16`, or too large for it, unchanged.
/// Fails if the model's IR version or opset is too old for the nodes to be added,
/// or if no weight can be rewritten.
pub fn quantize_model(model: &[u8], precision: Precision) -> Result<Vec<u8>, String> {
    let model = parse_model(model)?;
    // Before IR 4 every initializer had to be a graph input as well.
    if model.ir_version < 4 {
        return Err(format!(
            "ONNX IR version {} is not supported (4 or newer is required)",
            model.ir_version
        ));
    }
    let required = match precision {
        Precision::Fp16 => 9,
        Precision::Int8Tensor => 10,
        Precision::Int8Channel => 13,
    };
    if model.opset < required {
        return Err(format!(
            "{precision:?} needs opset {required} or newer, the model uses {}",
            model.opset
        ));
    }

    let inputs = graph_inputs(&model.graph)?;
    let tensors = initializer_tensors(&model.graph)?;
    let mut used = used_names(&model.graph)?;
    // New graph fields: the added nodes first, which keeps the graph in topological order.
    let mut nodes = Vec::new();
    let mut rest = Vec::new();
    let mut tensors = tensors.iter();
    let mut rewritten = 0;

    for f in &model.graph {
        if f.number != 5 {
            rest.extend_from_slice(f.raw);
            continue;
        }
        let t = tensors
            .next()
            .ok_or_else(|| malformed("initializer count"))?;
        let values = match t.data_type {
            FLOAT | FLOAT16 => t.floats()?,
            _ => Vec::new(),
        };
        let eligible = is_quantizable(t, &values, &inputs)
            && (precision != Precision::Fp16
                || (t.data_type == FLOAT && values.iter().all(|v| v.abs() <= f16::MAX.to_f32())));
        if !eligible {
            rest.extend_from_slice(f.raw);
            continue;
        }
        rewritten += 1;
        let cast_name = fresh_name(&mut used, t.name, "cast");
        if precision == Precision::Fp16 {
            let half = fresh_name(&mut used, t.name, "fp16");
            let raw = quantize_fp16_bytes(&values);
            put_bytes(&mut rest, 5, &tensor_proto(&half, FLOAT16, &t.dims, &raw));
            let node = node_proto(
                "Cast",
                &cast_name,
                &[&half],
                t.name,
                Some(("to", FLOAT as u64)),
            );
            put_bytes(&mut nodes, 1, &node);
            continue;
        }

        let per_channel = precision == Precision::Int8Channel;
        let q = quantize_int8_symmetric(&values, &t.dims, per_channel);
        let data = fresh_name(&mut used, t.name, "quantized");
        let scale = fresh_name(&mut used, t.name, "scale");
        let zero = fresh_name(&mut used, t.name, "zero_point");
        // A per-tensor scale must be a scalar: a 1-element vector means per-axis.
        let scale_dims: Vec<usize> = if per_channel {
            vec![q.scales.len()]
        } else {
            Vec::new()
        };
        let raw: Vec<u8> = q.data.iter().map(|&v| v as u8).collect();
        let scale_raw: Vec<u8> = q.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let zero_raw = vec![0u8; q.scales.len()];
        put_bytes(&mut rest, 5, &tensor_proto(&data, INT8, &t.dims, &raw));
        put_bytes(
            &mut rest,
            5,
            &tensor_proto(&scale, FLOAT, &scale_dims, &scale_raw),
        );
        put_bytes(
            &mut rest,
            5,
            &tensor_proto(&zero, INT8, &scale_dims, &zero_raw),
        );

        // DequantizeLinear yields FLOAT here, so FLOAT16 weights need a Cast back.
        let dequantized = if t.data_type == FLOAT16 {
            fresh_name(&mut used, t.name, "dequantized")
        } else {
            t.name.to_string()
        };
        let dq_name = fresh_name(&mut used, t.name, "dq");
        let node = node_proto(
            "DequantizeLinear",
            &dq_name,
            &[&data, &scale, &zero],
            &dequantized,
            per_channel.then_some(("axis", 0)),
        );
        put_bytes(&mut nodes, 1, &node);
        if t.data_type == FLOAT16 {
            let node = node_proto(
                "Cast",
                &cast_name,
                &[&dequantized],
                t.name,
                Some(("to", FLOAT16 as u64)),
            );
            put_bytes(&mut nodes, 1, &node);
        }
    }
    if rewritten == 0 {
        return Err(format!("No weights can be rewritten as {precision:?}"));
    }

    nodes.append(&mut rest);
    let mut out = Vec::new();
    for f in &model.fields {
        if f.number == 7 {
            put_bytes(&mut out, 7, &nodes);
        } else {
            out.extend_from_slice(f.raw);
        }
    }
    Ok(out)
}
