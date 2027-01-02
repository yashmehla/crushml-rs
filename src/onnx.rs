//! Pure-Rust `.onnx` weight reader and `FP16` / `INT8` QDQ rewriter.
//!
//! Only the protobuf fields needed to find and replace initializers are decoded.
//! Every other field is copied byte for byte. The input is treated as untrusted:
//! lengths, shapes and element counts are checked before any data is read.
//!
//! Rewritten weights keep their original name, now produced by an added node, so the
//! model's inputs, outputs and operators are unchanged:
//!
//! * `FP16`: a `FLOAT16` tensor followed by `Cast`.
//! * `INT8`: an `INT8` tensor followed by `DequantizeLinear` (weight-only QDQ,
//!   symmetric, zero point 0). Activations are not quantized.
//!
//! A weight is rewritten only if it is a finite `FLOAT` or `FLOAT16` tensor of rank 2
//! or higher, stored in an initializer that is not also a graph input or in the `value`
//! of a `Constant` node. Biases, scalars and other constants keep their exact values.
//!
//! Subgraphs in node attributes (`If`, `Loop`, `Scan`) are included at any depth up to
//! [`MAX_GRAPH_DEPTH`]. Their weights stay in the graph they were in. Sparse tensors and
//! the bodies of model-local functions are left alone.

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

/// How deep graphs may be nested, the main graph included. Protobuf readers stop at 100
/// nested messages by default, and every nested graph takes three.
pub const MAX_GRAPH_DEPTH: usize = 32;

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

/// An initializer, or a weight stored in a `Constant` node.
#[derive(Debug, Clone)]
pub struct Initializer {
    /// Inside a subgraph this is `<output>:<attribute>:<name>`, with the first output of
    /// the node that holds the subgraph, because two branches can use the same name.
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
    /// Named like an [`Initializer`].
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

/// `output` names the tensor of a `Constant` node, whose own name has no meaning.
fn parse_tensor<'a>(buf: &'a [u8], output: Option<&'a str>) -> Result<Tensor<'a>, String> {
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
    let name = output.unwrap_or(name);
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
    opset_imports: Vec<(&'a str, u64)>,
}

fn parse_model(bytes: &[u8]) -> Result<Model<'_>, String> {
    let fields = parse(bytes)?;
    let mut opset_imports = Vec::new();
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
                opset_imports.push((domain, version));
                if domain.is_empty() || domain == "ai.onnx" {
                    opset = version;
                }
            }
            _ => {}
        }
    }
    let graph = parse(graph.ok_or_else(|| "Not an ONNX model: it has no graph".to_string())?)?;
    opset_imports.sort_unstable();
    Ok(Model {
        fields,
        graph,
        ir_version,
        opset,
        opset_imports,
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

/// The parts of a `NodeProto` needed to find and follow weights.
struct Node<'a> {
    inputs: Vec<&'a str>,
    outputs: Vec<&'a str>,
    name: &'a str,
    op: &'a str,
    domain: &'a str,
    axis: u64,
    to: u64,
    /// The tensor in the `value` attribute.
    value: Option<&'a [u8]>,
    /// Graphs in the attributes, each with a label that is unique in this node.
    graphs: Vec<(Label<'a>, &'a [u8])>,
}

/// An attribute name, with the position in the list for an attribute with several graphs.
#[derive(PartialEq, Eq)]
struct Label<'a>(&'a str, Option<usize>);

impl std::fmt::Display for Label<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.1 {
            Some(i) => write!(f, "{}[{i}]", self.0),
            None => f.write_str(self.0),
        }
    }
}

fn parse_node(buf: &[u8]) -> Result<Node<'_>, String> {
    let mut node = Node {
        inputs: Vec::new(),
        outputs: Vec::new(),
        name: "",
        op: "",
        domain: "",
        axis: 1,
        to: 0,
        value: None,
        graphs: Vec::new(),
    };
    for f in parse(buf)? {
        match f.number {
            1 => node.inputs.push(f.string()?),
            2 => node.outputs.push(f.string()?),
            3 => node.name = f.string()?,
            4 => node.op = f.string()?,
            7 => node.domain = f.string()?,
            5 => {
                let attribute = parse(f.bytes()?)?;
                let (mut key, mut int) = ("", 0);
                for a in &attribute {
                    match a.number {
                        1 => key = a.string()?,
                        3 => int = a.varint()?,
                        _ => {}
                    }
                }
                match key {
                    "axis" => node.axis = int,
                    "to" => node.to = int,
                    _ => {}
                }
                let mut listed = 0;
                for a in &attribute {
                    match a.number {
                        5 if key == "value" => node.value = Some(a.bytes()?),
                        6 => node.graphs.push((Label(key, None), a.bytes()?)),
                        11 => {
                            node.graphs.push((Label(key, Some(listed)), a.bytes()?));
                            listed += 1;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(node)
}

impl<'a> Node<'a> {
    fn is_conversion(&self) -> bool {
        matches!(self.domain, "" | "ai.onnx") && matches!(self.op, "Cast" | "DequantizeLinear")
    }

    /// The tensor of a `Constant` node, named after the node's output.
    fn constant(&self) -> Result<Option<Tensor<'a>>, String> {
        match (self.value, self.outputs.as_slice()) {
            (Some(value), &[output])
                if self.op == "Constant" && matches!(self.domain, "" | "ai.onnx") =>
            {
                parse_tensor(value, Some(output)).map(Some)
            }
            _ => Ok(None),
        }
    }
}

/// The depth of a graph nested in one at `depth`. Every recursion goes through here.
fn nested(depth: usize) -> Result<usize, String> {
    if depth >= MAX_GRAPH_DEPTH {
        return Err(format!(
            "Graphs are nested more than {MAX_GRAPH_DEPTH} levels deep"
        ));
    }
    Ok(depth + 1)
}

/// A tensor stored in a graph.
struct Stored<'a> {
    tensor: Tensor<'a>,
    /// Whether it comes from a `Constant` node instead of an initializer.
    constant: bool,
}

/// Whether to report a stored tensor. Exporters write a `Constant` node for every shape,
/// axis and scalar, so only those that can be weights are of interest.
fn is_reported(constant: bool, data_type: i32, dims: &[usize]) -> bool {
    !constant || (matches!(data_type, FLOAT | FLOAT16) && dims.len() >= 2)
}

/// One graph of the model.
struct Scope<'a> {
    /// What goes in front of a name to make it unique in the model.
    prefix: String,
    inputs: HashSet<&'a str>,
    stored: Vec<Stored<'a>>,
    nodes: Vec<Node<'a>>,
    /// How often each name is read here, as a graph output, or in a nested graph.
    reads: HashMap<&'a str, usize>,
}

/// Bytes that prefixes may add to the names in a model, far more than a real one needs.
/// Every name in a subgraph repeats the prefix, so a long one in a small file could
/// otherwise take up a lot of memory.
const MAX_PREFIX_BYTES: usize = 64 << 20;

fn spend_prefix(budget: &mut usize, len: usize, names: usize) -> Result<(), String> {
    *budget = len
        .checked_mul(names)
        .and_then(|bytes| budget.checked_sub(bytes))
        .ok_or_else(|| "The names of nested graphs are too long".to_string())?;
    Ok(())
}

/// The main graph, followed by all nested ones.
fn read_scopes<'a>(graph: &[Field<'a>]) -> Result<Vec<Scope<'a>>, String> {
    let mut scopes = Vec::new();
    let mut budget = MAX_PREFIX_BYTES;
    add_scopes(graph, String::new(), 1, &mut budget, &mut scopes)?;
    let mut names = HashSet::new();
    for scope in &scopes {
        for s in &scope.stored {
            let name = format!("{}{}", scope.prefix, s.tensor.name);
            if names.contains(&name) {
                return Err(format!("Duplicate initializer '{name}'"));
            }
            names.insert(name);
        }
    }
    Ok(scopes)
}

/// Add a graph and the ones nested in it, and return the reads of names from outside.
fn add_scopes<'a>(
    graph: &[Field<'a>],
    prefix: String,
    depth: usize,
    budget: &mut usize,
    scopes: &mut Vec<Scope<'a>>,
) -> Result<HashMap<&'a str, usize>, String> {
    let mut stored = Vec::new();
    let mut nodes = Vec::new();
    let mut reads: HashMap<&str, usize> = HashMap::new();
    for f in graph {
        match f.number {
            1 => {
                let node = parse_node(f.bytes()?)?;
                for &input in &node.inputs {
                    *reads.entry(input).or_insert(0) += 1;
                }
                if let Some(tensor) = node.constant()? {
                    stored.push(Stored {
                        tensor,
                        constant: true,
                    });
                }
                nodes.push(node);
            }
            5 => stored.push(Stored {
                tensor: parse_tensor(f.bytes()?, None)?,
                constant: false,
            }),
            12 => *reads.entry(name_of(f.bytes()?, 1)?).or_insert(0) += 1,
            _ => {}
        }
    }

    // Stored tensors and node outputs are the names that can be reported.
    spend_prefix(budget, prefix.len(), stored.len() + nodes.len())?;
    let mut children = Vec::new();
    for node in &mut nodes {
        let output = node.outputs.iter().find(|o| !o.is_empty());
        for (label, bytes) in std::mem::take(&mut node.graphs) {
            let output = output.unwrap_or(&"");
            spend_prefix(budget, prefix.len() + output.len() + label.0.len(), 1)?;
            let prefix = format!("{prefix}{output}:{label}:");
            children.push((prefix, bytes));
        }
    }
    let local: HashSet<&str> = stored.iter().map(|s| s.tensor.name).collect();
    let index = scopes.len();
    scopes.push(Scope {
        prefix,
        inputs: graph_inputs(graph)?,
        stored,
        nodes,
        reads: HashMap::new(),
    });
    for (prefix, bytes) in children {
        for (name, n) in add_scopes(&parse(bytes)?, prefix, nested(depth)?, budget, scopes)? {
            *reads.entry(name).or_insert(0) += n;
        }
    }
    let outside = reads
        .iter()
        .filter(|(name, _)| !local.contains(*name))
        .map(|(&name, &n)| (name, n))
        .collect();
    scopes[index].reads = reads;
    Ok(outside)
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

/// Decode the initializers of all graphs, and the weights stored in `Constant` nodes.
/// Other `Constant` nodes and sparse initializers are not listed.
pub fn read_initializers(model: &[u8]) -> Result<Vec<Initializer>, String> {
    Ok(initializers_with_keep(model, &[])?.0)
}

pub(crate) fn initializers_with_keep(
    model: &[u8],
    patterns: &[String],
) -> Result<(Vec<Initializer>, Vec<String>), String> {
    let mut kept = Vec::new();
    let model = parse_model(model)?;
    let mut out = Vec::new();
    for scope in read_scopes(&model.graph)? {
        for Stored {
            tensor: t,
            constant,
        } in scope.stored
        {
            if !is_reported(constant, t.data_type, &t.dims) {
                continue;
            }
            let values = match t.data_type {
                FLOAT | FLOAT16 => Some(t.floats()?),
                _ => None,
            };
            let quantizable = values
                .as_deref()
                .is_some_and(|v| is_quantizable(&t, v, &scope.inputs));
            let name = format!("{}{}", scope.prefix, t.name);
            if quantizable && crate::engine::is_kept_fp16(t.name, patterns) {
                kept.push(name.clone());
            }
            out.push(Initializer {
                name,
                data_type: t.data_type,
                dims: t.dims,
                values,
                quantizable,
            });
        }
    }
    Ok((out, kept))
}

/// A float tensor computed from stored tensors only.
struct Decoded<'a> {
    values: Vec<f32>,
    dims: Vec<usize>,
    /// The tensors it is stored in, data first.
    sources: Vec<&'a str>,
    /// Whether the data comes from a `Constant` node.
    constant: bool,
}

struct DecodedGraph<'a> {
    tensors: BTreeMap<&'a str, Decoded<'a>>,
    /// How often a name is read by the nodes that were decoded.
    reads: HashMap<&'a str, usize>,
}

/// How many values may be decoded. Nodes can share one tensor, so this bounds what a
/// small file can expand into.
fn decode_budget(model_len: usize) -> usize {
    model_len.saturating_mul(4)
}

/// Collect the float tensors stored in a graph and follow them through `Cast` to a float
/// type and `INT8` `DequantizeLinear`.
fn decode_graph<'a>(budget: &mut usize, scope: &Scope<'a>) -> Result<DecodedGraph<'a>, String> {
    let by_name: BTreeMap<&str, &Stored> =
        scope.stored.iter().map(|s| (s.tensor.name, s)).collect();
    let mut out = BTreeMap::new();
    let mut reads = HashMap::new();
    for Stored {
        tensor: t,
        constant,
    } in &scope.stored
    {
        if matches!(t.data_type, FLOAT | FLOAT16) {
            let decoded = Decoded {
                values: t.floats()?,
                dims: t.dims.clone(),
                sources: vec![t.name],
                constant: *constant,
            };
            out.insert(t.name, decoded);
        }
    }

    let mut spend = |values: usize| {
        *budget = budget
            .checked_sub(values)
            .ok_or_else(|| "Decoded weights are far larger than the model".to_string())?;
        Ok::<(), String>(())
    };

    // Outputs of a DequantizeLinear, which may feed the Cast after it.
    for node in &scope.nodes {
        let (inputs, op) = (&node.inputs, node.op);
        let (Some(&first), Some(&output)) = (inputs.first(), node.outputs.last()) else {
            continue;
        };
        let decoded = if op == "Cast" {
            let Some(source) = out.get(first) else {
                continue;
            };
            if node.to != FLOAT as u64 && node.to != FLOAT16 as u64 {
                continue;
            }
            spend(source.values.len())?;
            let mut values = source.values.clone();
            if node.to == FLOAT16 as u64 {
                for v in &mut values {
                    *v = f16::from_f32(*v).to_f32();
                }
            }
            Decoded {
                values,
                dims: source.dims.clone(),
                sources: source.sources.clone(),
                constant: source.constant,
            }
        } else if op == "DequantizeLinear" {
            let tensor = |i: usize| {
                let stored = by_name.get(inputs.get(i)?)?;
                Some(&stored.tensor)
            };
            let (Some(q), Some(scale)) = (tensor(0), tensor(1)) else {
                continue;
            };
            if q.data_type != INT8 || (!scale.dims.is_empty() && node.axis != 0) {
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
            let zero = match tensor(2) {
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
                constant: by_name[first].constant,
            }
        } else {
            continue;
        };
        out.insert(output, decoded);
        for &input in inputs {
            *reads.entry(input).or_insert(0) += 1;
        }
    }
    out.retain(|_, t| is_reported(t.constant, FLOAT, &t.dims));
    Ok(DecodedGraph {
        tensors: out,
        reads,
    })
}

/// The float weights a model computes with, by name: stored `FLOAT`/`FLOAT16` tensors,
/// plus tensors read through `Cast` or an `INT8` `DequantizeLinear` with a scalar scale
/// or `axis = 0`. This covers everything [`quantize_model`] writes. Names and the
/// `Constant` nodes included are those of [`read_initializers`].
pub fn read_weights(model: &[u8]) -> Result<BTreeMap<String, Vec<f32>>, String> {
    let mut budget = decode_budget(model.len());
    let model = parse_model(model)?;
    let mut out = BTreeMap::new();
    for scope in read_scopes(&model.graph)? {
        for (name, t) in decode_graph(&mut budget, &scope)?.tensors {
            out.insert(format!("{}{name}", scope.prefix), t.values);
        }
    }
    Ok(out)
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

/// List the tensors stored in the model under the names the operators use.
///
/// A weight stored by [`quantize_model`] appears once, under its original name and
/// with its decoded values. The tensors behind it are left out, unless another node
/// reads them as well. Names and the `Constant` nodes included are those of
/// [`read_initializers`].
pub fn read_tensors(model: &[u8]) -> Result<Vec<ModelTensor>, String> {
    let mut budget = decode_budget(model.len());
    let model = parse_model(model)?;
    let mut out = Vec::new();
    for scope in read_scopes(&model.graph)? {
        let decoded = decode_graph(&mut budget, &scope)?;
        add_tensors(&scope, decoded, &mut out)?;
    }
    Ok(out)
}

fn add_tensors(
    scope: &Scope,
    DecodedGraph { tensors, reads }: DecodedGraph,
    out: &mut Vec<ModelTensor>,
) -> Result<(), String> {
    let only_decoded = |name: &str| {
        reads
            .get(name)
            .is_some_and(|n| scope.reads.get(name) == Some(n))
    };
    let full_name = |name: &str| format!("{}{name}", scope.prefix);

    let mut by_name = BTreeMap::new();
    for Stored {
        tensor: t,
        constant,
    } in &scope.stored
    {
        let data = t.to_tensor_data()?;
        let encoded = if data.is_none() {
            t.encoded_data()
        } else {
            Vec::new()
        };
        let stored_bytes = data.as_ref().map_or(encoded.len(), |d| d.raw.len());
        let tensor = ModelTensor {
            name: full_name(t.name),
            stored_type: type_name(t.data_type),
            stored_bytes,
            dims: t.dims.clone(),
            data: data.map_or(ModelTensorData::Opaque(encoded), ModelTensorData::Values),
        };
        let listed = is_reported(*constant, t.data_type, &t.dims) && !only_decoded(t.name);
        by_name.insert(t.name, (tensor, listed));
    }

    for (name, t) in tensors {
        if only_decoded(name) || by_name.contains_key(name) {
            continue;
        }
        let stored: Vec<&ModelTensor> = t
            .sources
            .iter()
            .filter_map(|s| by_name.get(s).map(|(tensor, _)| tensor))
            .collect();
        out.push(ModelTensor {
            name: full_name(name),
            stored_type: stored.first().map_or("UNKNOWN", |s| s.stored_type),
            stored_bytes: stored.iter().map(|s| s.stored_bytes).sum(),
            data: ModelTensorData::Values(TensorData::from_f32(name, t.dims.clone(), &t.values)),
            dims: t.dims,
        });
    }
    out.extend(
        by_name
            .into_values()
            .filter(|(_, listed)| *listed)
            .map(|(t, _)| t),
    );
    Ok(())
}

/// A name not used anywhere in the model.
fn fresh_name(used: &mut HashSet<String>, base: &str, suffix: &str) -> String {
    let mut name = format!("{base}__{suffix}");
    let mut n = 1;
    while !used.insert(name.clone()) {
        name = format!("{base}__{suffix}_{n}");
        n += 1;
    }
    name
}

/// Collect the names in a graph and in the ones nested in it. A nested graph sees the
/// names around it, so an added name must be new to all of them.
fn add_used_names(graph: &[Field], depth: usize, used: &mut HashSet<String>) -> Result<(), String> {
    for f in graph {
        match f.number {
            1 => {
                let node = parse_node(f.bytes()?)?;
                used.extend(
                    node.inputs
                        .iter()
                        .chain(&node.outputs)
                        .map(|n| n.to_string()),
                );
                used.insert(node.name.to_string());
                for (_, bytes) in node.graphs {
                    add_used_names(&parse(bytes)?, nested(depth)?, used)?;
                }
            }
            5 | 15 => {
                used.insert(initializer_name(f)?.to_string());
            }
            11..=13 => {
                used.insert(name_of(f.bytes()?, 1)?.to_string());
            }
            _ => {}
        }
    }
    Ok(())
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

/// The `value` attribute of a `Constant` node.
fn value_attribute(tensor: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    put_bytes(&mut out, 1, b"value");
    put_bytes(&mut out, 5, tensor);
    put_uint(&mut out, 20, 4); // AttributeProto.AttributeType.TENSOR
    out
}

/// What replaces a weight.
struct Replacement {
    /// Names and encoded `TensorProto`s, data first.
    tensors: Vec<(String, Vec<u8>)>,
    /// Encoded `NodeProto`s that compute the weight from them.
    nodes: Vec<Vec<u8>>,
}

struct Rewriter<'a> {
    patterns: &'a [String],
    precision: Precision,
    used: HashSet<String>,
    rewritten: usize,
}

impl Rewriter<'_> {
    /// Returns `None` if the tensor has to stay as it is.
    fn weight(
        &mut self,
        t: &Tensor,
        inputs: &HashSet<&str>,
    ) -> Result<Option<Replacement>, String> {
        let values = match t.data_type {
            FLOAT | FLOAT16 => t.floats()?,
            _ => Vec::new(),
        };
        let precision = if crate::engine::is_kept_fp16(t.name, self.patterns) {
            Precision::Fp16
        } else {
            self.precision
        };
        let eligible = is_quantizable(t, &values, inputs)
            && (precision != Precision::Fp16
                || (t.data_type == FLOAT && values.iter().all(|v| v.abs() <= f16::MAX.to_f32())));
        if !eligible {
            return Ok(None);
        }
        self.rewritten += 1;
        let used = &mut self.used;
        let cast_name = fresh_name(used, t.name, "cast");
        if precision == Precision::Fp16 {
            let half = fresh_name(used, t.name, "fp16");
            let raw = quantize_fp16_bytes(&values);
            let tensor = tensor_proto(&half, FLOAT16, &t.dims, &raw);
            let to = Some(("to", FLOAT as u64));
            return Ok(Some(Replacement {
                nodes: vec![node_proto("Cast", &cast_name, &[&half], t.name, to)],
                tensors: vec![(half, tensor)],
            }));
        }

        let per_channel = precision == Precision::Int8Channel;
        let q = quantize_int8_symmetric(&values, &t.dims, per_channel);
        let data = fresh_name(used, t.name, "quantized");
        let scale = fresh_name(used, t.name, "scale");
        let zero = fresh_name(used, t.name, "zero_point");
        // A per-tensor scale must be a scalar: a 1-element vector means per-axis.
        let scale_dims: Vec<usize> = if per_channel {
            vec![q.scales.len()]
        } else {
            Vec::new()
        };
        let raw: Vec<u8> = q.data.iter().map(|&v| v as u8).collect();
        let scale_raw: Vec<u8> = q.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let zero_raw = vec![0u8; q.scales.len()];

        // DequantizeLinear yields FLOAT here, so FLOAT16 weights need a Cast back.
        let dequantized = if t.data_type == FLOAT16 {
            fresh_name(used, t.name, "dequantized")
        } else {
            t.name.to_string()
        };
        let dq_name = fresh_name(used, t.name, "dq");
        let mut nodes = vec![node_proto(
            "DequantizeLinear",
            &dq_name,
            &[&data, &scale, &zero],
            &dequantized,
            per_channel.then_some(("axis", 0)),
        )];
        if t.data_type == FLOAT16 {
            let to = Some(("to", FLOAT16 as u64));
            nodes.push(node_proto("Cast", &cast_name, &[&dequantized], t.name, to));
        }
        let data_tensor = tensor_proto(&data, INT8, &t.dims, &raw);
        let scale_tensor = tensor_proto(&scale, FLOAT, &scale_dims, &scale_raw);
        let zero_tensor = tensor_proto(&zero, INT8, &scale_dims, &zero_raw);
        Ok(Some(Replacement {
            tensors: vec![
                (data, data_tensor),
                (scale, scale_tensor),
                (zero, zero_tensor),
            ],
            nodes,
        }))
    }

    /// Returns `None` if nothing in the graph changes, so it can be copied as it is.
    fn graph(&mut self, graph: &[Field], depth: usize) -> Result<Option<Vec<u8>>, String> {
        let before = self.rewritten;
        let inputs = graph_inputs(graph)?;
        // The nodes for initializers go first, which keeps the graph in topological order.
        let mut nodes = Vec::new();
        let mut rest = Vec::new();
        for f in graph {
            let changed = match f.number {
                1 => self.node(f.bytes()?, &inputs, depth, &mut rest)?,
                5 => match self.weight(&parse_tensor(f.bytes()?, None)?, &inputs)? {
                    Some(new) => {
                        for (_, tensor) in &new.tensors {
                            put_bytes(&mut rest, 5, tensor);
                        }
                        for node in &new.nodes {
                            put_bytes(&mut nodes, 1, node);
                        }
                        true
                    }
                    None => false,
                },
                _ => false,
            };
            if !changed {
                rest.extend_from_slice(f.raw);
            }
        }
        nodes.append(&mut rest);
        Ok((self.rewritten > before).then_some(nodes))
    }

    /// Append what replaces a node to `out`, or return `false` if it does not change.
    fn node(
        &mut self,
        bytes: &[u8],
        inputs: &HashSet<&str>,
        depth: usize,
        out: &mut Vec<u8>,
    ) -> Result<bool, String> {
        let node = parse_node(bytes)?;
        if let Some(t) = node.constant()? {
            let Some(new) = self.weight(&t, inputs)? else {
                return Ok(false);
            };
            // The first tensor takes the place of the old one in the original node.
            let mut first = Vec::new();
            for f in parse(bytes)? {
                let replaced =
                    f.number == 2 || (f.number == 5 && name_of(f.bytes()?, 1)? == "value");
                if !replaced {
                    first.extend_from_slice(f.raw);
                }
            }
            for (i, (name, tensor)) in new.tensors.iter().enumerate() {
                let mut constant = if i == 0 {
                    std::mem::take(&mut first)
                } else {
                    let mut constant = Vec::new();
                    put_bytes(&mut constant, 4, b"Constant");
                    constant
                };
                put_bytes(&mut constant, 2, name.as_bytes());
                put_bytes(&mut constant, 5, &value_attribute(tensor));
                put_bytes(out, 1, &constant);
            }
            for node in &new.nodes {
                put_bytes(out, 1, node);
            }
            return Ok(true);
        }
        if node.graphs.is_empty() {
            return Ok(false);
        }

        let before = self.rewritten;
        let mut new = Vec::new();
        for f in parse(bytes)? {
            if f.number != 5 {
                new.extend_from_slice(f.raw);
                continue;
            }
            let mut attribute = Vec::new();
            for a in parse(f.bytes()?)? {
                let graph = match a.number {
                    6 | 11 => self.graph(&parse(a.bytes()?)?, nested(depth)?)?,
                    _ => None,
                };
                match graph {
                    Some(graph) => put_bytes(&mut attribute, a.number, &graph),
                    None => attribute.extend_from_slice(a.raw),
                }
            }
            put_bytes(&mut new, 5, &attribute);
        }
        if self.rewritten == before {
            return Ok(false);
        }
        put_bytes(out, 1, &new);
        Ok(true)
    }
}

/// Check the graph invariants that must survive a weight rewrite. This is not a
/// general ONNX checker: unchanged operators, types and shapes are not validated.
pub fn validate_rewritten_graph(
    original_bytes: &[u8],
    rewritten_bytes: &[u8],
) -> Result<(), String> {
    validate_rewrite(
        &parse_model(original_bytes)?,
        &parse_model(rewritten_bytes)?,
    )
}

fn validate_rewrite(original: &Model, rewritten: &Model) -> Result<(), String> {
    if original.opset_imports != rewritten.opset_imports {
        return Err("ONNX rewrite changed opset imports".into());
    }
    validate_scope(&original.graph, &rewritten.graph, &mut Vec::new())
}

fn validate_scope<'a>(
    original: &[Field],
    rewritten: &[Field<'a>],
    visible: &mut Vec<HashSet<&'a str>>,
) -> Result<(), String> {
    fn names<'a>(fields: &[Field<'a>], number: u64) -> Result<Vec<&'a str>, String> {
        fields
            .iter()
            .filter(|f| f.number == number)
            .map(|f| name_of(f.bytes()?, 1))
            .collect()
    }
    let inputs = names(rewritten, 11)?;
    if names(original, 11)? != inputs {
        return Err("ONNX rewrite changed graph inputs".into());
    }
    if names(original, 12)? != names(rewritten, 12)? {
        return Err("ONNX rewrite changed graph outputs".into());
    }

    let mut values = HashSet::new();
    for f in rewritten.iter().filter(|f| matches!(f.number, 5 | 15)) {
        let name = initializer_name(f)?;
        if !values.insert(name) {
            return Err(format!("Duplicate initializer '{name}'"));
        }
    }
    values.extend(inputs); // An initializer may supply the default for a graph input.
    visible.push(values);

    let mut existing = HashSet::new();
    let mut children = Vec::new();
    for f in original.iter().filter(|f| f.number == 1) {
        let raw = f.bytes()?;
        let node = parse_node(raw)?;
        if node.is_conversion() {
            existing.insert(raw);
        }
        children.extend(node.graphs);
    }
    // The rewrite may insert conversion or Constant nodes but never reorders
    // the nodes/attributes containing subgraphs. Each sibling gets its own scope.
    let mut children = children.into_iter();
    for f in rewritten.iter().filter(|f| f.number == 1) {
        let raw = f.bytes()?;
        let node = parse_node(raw)?;
        if node.is_conversion() && !existing.contains(raw) {
            let required = if node.op == "Cast" { 1 } else { 2 };
            if node.inputs.len() < required || node.inputs[..required].contains(&"") {
                return Err(format!("{} is missing a required input", node.op));
            }
            for input in node.inputs.iter().filter(|name| !name.is_empty()) {
                if !visible.iter().rev().any(|scope| scope.contains(input)) {
                    return Err(format!("{} references undefined input '{input}'", node.op));
                }
            }
        }
        for (label, graph) in node.graphs {
            let (old_label, old_graph) = children.next().ok_or("ONNX rewrite added a subgraph")?;
            if old_label != label {
                return Err(format!(
                    "ONNX rewrite changed subgraph '{old_label}' to '{label}'"
                ));
            }
            nested(visible.len())?;
            validate_scope(&parse(old_graph)?, &parse(graph)?, visible)?;
        }
        let local = visible.last_mut().expect("the current graph scope");
        for output in node.outputs.into_iter().filter(|name| !name.is_empty()) {
            if !local.insert(output) {
                return Err(format!("Duplicate definition of node output '{output}'"));
            }
        }
    }
    if children.next().is_some() {
        return Err("ONNX rewrite removed a subgraph".into());
    }
    visible.pop();
    Ok(())
}

/// Sparse initializers take their name from the values tensor (field 1).
fn initializer_name<'a>(f: &Field<'a>) -> Result<&'a str, String> {
    if f.number == 15 {
        for sparse in parse(f.bytes()?)? {
            if sparse.number == 1 {
                return name_of(sparse.bytes()?, 8);
            }
        }
        return Err(malformed("sparse initializer without values"));
    }
    name_of(f.bytes()?, 8)
}

/// Rewrite the quantizable weights of a model and return the new model's bytes.
///
/// `FP16` leaves tensors that are already `FLOAT16`, or too large for it, unchanged.
/// Fails if the model's IR version or opset is too old for the nodes to be added,
/// or if no weight can be rewritten.
pub fn quantize_model(model: &[u8], precision: Precision) -> Result<Vec<u8>, String> {
    quantize_with_keep(model, precision, &[])
}

pub(crate) fn quantize_with_keep(
    model: &[u8],
    precision: Precision,
    patterns: &[String],
) -> Result<Vec<u8>, String> {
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

    // Rejects duplicate names and broken tensors before anything is written.
    read_scopes(&model.graph)?;
    let mut used = HashSet::new();
    add_used_names(&model.graph, 1, &mut used)?;
    let mut rewriter = Rewriter {
        patterns,
        precision,
        used,
        rewritten: 0,
    };
    let Some(graph) = rewriter.graph(&model.graph, 1)? else {
        return Err(format!("No weights can be rewritten as {precision:?}"));
    };

    let mut out = Vec::new();
    for f in &model.fields {
        if f.number == 7 {
            put_bytes(&mut out, 7, &graph);
        } else {
            out.extend_from_slice(f.raw);
        }
    }
    validate_rewrite(&model, &parse_model(&out)?)?;
    Ok(out)
}
