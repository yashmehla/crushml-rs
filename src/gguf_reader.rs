//! Pure-Rust `.gguf` reader for checking exported files.
//!
//! Follows the GGUF v2/v3 layout and the rules llama.cpp applies when it loads a file, so
//! a file that parses here has a header, tensor offsets and block sizes that agree.
//! Malformed input returns an error.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use half::f16;
use serde::Serialize;

use crate::safetensors::{write_safetensors, DType, TensorData};

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_DIMS: u32 = 4;

/// Values per `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, or `Q8_1` block.
pub const BLOCK_LEN: usize = 32;
/// An `f16` scale followed by 32 packed nibbles.
const Q4_0_BLOCK_BYTES: usize = 18;
/// An `f16` scale, an `f16` minimum offset, and 32 packed nibbles.
const Q4_1_BLOCK_BYTES: usize = 20;
/// An `f16` scale, a `u32` of high bits, and 32 packed low nibbles.
const Q5_0_BLOCK_BYTES: usize = 22;
/// An `f16` scale followed by 32 signed bytes.
const Q8_0_BLOCK_BYTES: usize = 34;
/// An `f16` scale, an `f16` weighted sum (`d * sum(qs)`), and 32 signed bytes.
const Q8_1_BLOCK_BYTES: usize = 36;

/// A metadata value. Arrays keep their elements in file order.
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
}

/// How a tensor's elements are stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufType {
    /// 32-value blocks of 4-bit values with one scale each.
    Q4_0,
    /// 32-value blocks of 4-bit unsigned values with one scale and minimum offset each.
    Q4_1,
    /// 32-value blocks of 5-bit values with one scale each.
    Q5_0,
    /// 32-value blocks of 8-bit values with one scale each.
    Q8_0,
    /// 32-value blocks of 8-bit signed values with a scale and precomputed weighted sum.
    ///
    /// In GGML/llama.cpp, Q8_1 is primarily an intermediate dot-product format rather than
    /// a standard stored weight format; element reconstruction (`q * d`) is provided as an
    /// additional crushml capability.
    Q8_1,
    /// Unquantized elements.
    Plain(DType),
}

impl GgufType {
    fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::Plain(DType::F32),
            1 => Self::Plain(DType::F16),
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            24 => Self::Plain(DType::I8),
            25 => Self::Plain(DType::I16),
            26 => Self::Plain(DType::I32),
            27 => Self::Plain(DType::I64),
            28 => Self::Plain(DType::F64),
            30 => Self::Plain(DType::BF16),
            _ => return None,
        })
    }

    /// The type ID in the file, or `None` if GGUF has no such type.
    pub(crate) fn id(&self) -> Option<u32> {
        Some(match self {
            Self::Plain(DType::F32) => 0,
            Self::Plain(DType::F16) => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Plain(DType::I8) => 24,
            Self::Plain(DType::I16) => 25,
            Self::Plain(DType::I32) => 26,
            Self::Plain(DType::I64) => 27,
            Self::Plain(DType::F64) => 28,
            Self::Plain(DType::BF16) => 30,
            Self::Plain(_) => return None,
        })
    }

    /// Human-readable type name matching GGUF / safetensors labels.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Plain(dtype) => dtype.as_str(),
        }
    }

    /// Values and bytes in the smallest unit of this type.
    pub(crate) fn block(&self) -> (usize, usize) {
        match self {
            Self::Q4_0 => (BLOCK_LEN, Q4_0_BLOCK_BYTES),
            Self::Q4_1 => (BLOCK_LEN, Q4_1_BLOCK_BYTES),
            Self::Q5_0 => (BLOCK_LEN, Q5_0_BLOCK_BYTES),
            Self::Q8_0 => (BLOCK_LEN, Q8_0_BLOCK_BYTES),
            Self::Q8_1 => (BLOCK_LEN, Q8_1_BLOCK_BYTES),
            Self::Plain(dtype) => {
                let bytes = match dtype {
                    DType::F64 | DType::I64 | DType::U64 => 8,
                    DType::F32 | DType::I32 | DType::U32 => 4,
                    DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
                    DType::F8E4M3 | DType::F8E5M2 | DType::I8 | DType::U8 | DType::BOOL => 1,
                };
                (1, bytes)
            }
        }
    }
}

/// One tensor and its raw data.
#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    pub dtype: GgufType,
    /// Row-major like [`TensorData::shape`], the reverse of the order in the file.
    pub shape: Vec<usize>,
    /// Start of the data, counted from the beginning of the tensor data section.
    pub offset: u64,
    pub raw: Vec<u8>,
}

impl GgufTensor {
    /// Decode the tensor to `f32`, dequantizing `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, and `Q8_1` blocks.
    pub fn to_f32(&self) -> Result<Vec<f32>, String> {
        match &self.dtype {
            GgufType::Q4_0 => Ok(dequantize_q4_0(&self.raw)),
            GgufType::Q4_1 => Ok(dequantize_q4_1(&self.raw)),
            GgufType::Q5_0 => Ok(dequantize_q5_0(&self.raw)),
            GgufType::Q8_0 => Ok(dequantize_q8_0(&self.raw)),
            GgufType::Q8_1 => Ok(dequantize_q8_1(&self.raw)),
            GgufType::Plain(dtype) => TensorData {
                name: self.name.clone(),
                dtype: dtype.clone(),
                shape: self.shape.clone(),
                raw: self.raw.clone(),
            }
            .to_f32(),
        }
    }
}

/// A parsed `.gguf` file.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub metadata: BTreeMap<String, MetaValue>,
    /// Tensors in file order.
    pub tensors: Vec<GgufTensor>,
}

impl GgufFile {
    /// Find a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

/// Dequantize `Q8_0` blocks. Trailing bytes that do not fill a block are ignored.
pub fn dequantize_q8_0(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / Q8_0_BLOCK_BYTES * BLOCK_LEN);
    for block in raw.chunks_exact(Q8_0_BLOCK_BYTES) {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        out.extend(block[2..].iter().map(|&b| f32::from(b as i8) * scale));
    }
    out
}

/// Dequantize `Q8_1` blocks as `q * d`.
///
/// Official GGML/llama.cpp
/// ([`ggml_type_traits`](https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml.c#L754-L760))
/// does not define a `dequantize_row_q8_1` helper because `Q8_1` is primarily an
/// intermediate dot-product format; the auxiliary `s = sum(qs) * d` field at bytes
/// `2..4` is **not** an additive offset and is ignored during element reconstruction.
///
/// Trailing bytes that do not fill a block are ignored.
pub fn dequantize_q8_1(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / Q8_1_BLOCK_BYTES * BLOCK_LEN);
    for block in raw.chunks_exact(Q8_1_BLOCK_BYTES) {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        out.extend(block[4..].iter().map(|&b| f32::from(b as i8) * scale));
    }
    out
}

/// Dequantize `Q4_0` blocks. Trailing bytes that do not fill a block are ignored.
pub fn dequantize_q4_0(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / Q4_0_BLOCK_BYTES * BLOCK_LEN);
    for block in raw.chunks_exact(Q4_0_BLOCK_BYTES) {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let value = |nibble: u8| (f32::from(nibble) - 8.0) * scale;
        // Low nibbles hold the first 16 values and high nibbles the last 16.
        out.extend(block[2..].iter().map(|&b| value(b & 0x0F)));
        out.extend(block[2..].iter().map(|&b| value(b >> 4)));
    }
    out
}

/// Dequantize `Q4_1` blocks as `nibble * d + m`.
///
/// Follows GGML [`dequantize_row_q4_1`](https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c#L482-L500):
/// low nibbles hold the first 16 values and high nibbles hold the last 16.
/// Trailing bytes that do not fill a block are ignored.
pub fn dequantize_q4_1(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / Q4_1_BLOCK_BYTES * BLOCK_LEN);
    for block in raw.chunks_exact(Q4_1_BLOCK_BYTES) {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let min = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let value = |nibble: u8| f32::from(nibble) * scale + min;
        out.extend(block[4..].iter().map(|&b| value(b & 0x0F)));
        out.extend(block[4..].iter().map(|&b| value(b >> 4)));
    }
    out
}

/// Dequantize `Q5_0` blocks as `(q - 16) * d`.
///
/// Follows GGML [`dequantize_row_q5_0`](https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c):
/// low nibbles hold the first 16 values, high nibbles the last 16, and bit `i` of
/// the `u32` is the fifth bit of value `i`.
/// Trailing bytes that do not fill a block are ignored.
pub fn dequantize_q5_0(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / Q5_0_BLOCK_BYTES * BLOCK_LEN);
    for block in raw.chunks_exact(Q5_0_BLOCK_BYTES) {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let high_bits = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
        let value = |nibble: u8, index: usize| {
            let high_bit = ((high_bits >> index) & 1) as u8;
            (f32::from(nibble | (high_bit << 4)) - 16.0) * scale
        };
        let packed = &block[6..];
        out.extend((0..16).map(|i| value(packed[i] & 0x0F, i)));
        out.extend((0..16).map(|i| value(packed[i] >> 4, i + 16)));
    }
    out
}

/// Summary returned by [`gguf_to_safetensors`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GgufConversionSummary {
    /// Total number of tensors written to the output `.safetensors` file.
    pub tensor_count: usize,
    /// Number of block-quantized tensors (`Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q8_1`) dequantized to `F32`.
    ///
    /// Unquantized plain tensors preserved with their original dtype and raw bytes are
    /// excluded from this count.
    pub converted_count: usize,
    /// Total size of the written `.safetensors` file in bytes.
    pub bytes_written: u64,
}

fn paths_refer_to_same_file(input: &Path, output: &Path) -> bool {
    if input == output {
        return true;
    }
    match (fs::canonicalize(input), fs::canonicalize(output)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn checked_element_count(name: &str, shape: &[usize]) -> Result<usize, String> {
    shape.iter().try_fold(1_usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| format!("Tensor '{name}' has overflowing shape {shape:?}"))
    })
}

/// Convert a `.gguf` file into a `.safetensors` file.
///
/// # Supported formats and dtype mapping
///
/// - Block-quantized tensors are dequantized to `F32` (lossy relative to the original
///   pre-quantized floating-point weights) via [`GgufTensor::to_f32`]:
///   - `Q4_0` → `F32`
///   - `Q4_1` → `F32`
///   - `Q5_0` → `F32`
///   - `Q8_0` → `F32`
///   - `Q8_1` → `F32` (element reconstruction `q * d`; auxiliary sum `s` is ignored)
/// - Supported plain tensors keep their exact [`DType`] and raw bytes without float
///   conversion (`F32`, `F16`, `BF16`, `F64`, `I8`, `I16`, `I32`, `I64` from GGUF files).
/// - Tensor names, logical row-major shapes (without double-reversing GGUF file order),
///   and element counts are preserved.
///
/// # Summary
///
/// [`GgufConversionSummary::converted_count`] counts only block-quantized tensors
/// dequantized to `F32`; plain passthrough tensors are counted in `tensor_count` only.
///
/// # Errors, overwrite behavior, metadata, and memory
///
/// - Rejects colliding input/output paths (note: hard-linked aliases are not detected via
///   portable `std` metadata), malformed/truncated/unsupported GGUF files, duplicate tensor
///   names, the reserved safetensors `__metadata__` key, and shape/byte-length mismatches.
/// - All input parsing, validation, and conversion finish **before** calling
///   [`write_safetensors`], so invalid inputs leave any existing destination untouched.
///   Once validation succeeds, [`write_safetensors`] creates or overwrites `output`
///   directly (publication is **not** atomic on mid-write filesystem errors).
/// - GGUF metadata is intentionally omitted because its typed values (scalars, bools,
///   arrays) have no lossless standard mapping to safetensors string-only `__metadata__`.
/// - This is **not** a streaming conversion: [`read_gguf`] loads the entire input into
///   memory and conversion materializes all output tensors before writing.
pub fn gguf_to_safetensors(input: &Path, output: &Path) -> Result<GgufConversionSummary, String> {
    if paths_refer_to_same_file(input, output) {
        return Err(format!(
            "Input and output paths refer to the same file: {}",
            input.display()
        ));
    }

    let file = read_gguf(input)?;
    let mut seen_names = HashSet::with_capacity(file.tensors.len());
    let mut out_tensors = Vec::with_capacity(file.tensors.len());
    let mut converted_count = 0_usize;

    for tensor in file.tensors {
        if tensor.name == "__metadata__" {
            return Err("Tensor name '__metadata__' is reserved by the safetensors format".into());
        }
        if !seen_names.insert(tensor.name.clone()) {
            return Err(format!("Duplicate GGUF tensor '{}'", tensor.name));
        }

        let expected_elems = checked_element_count(&tensor.name, &tensor.shape)?;

        match &tensor.dtype {
            GgufType::Q4_0 | GgufType::Q4_1 | GgufType::Q5_0 | GgufType::Q8_0 | GgufType::Q8_1 => {
                let expected_bytes = data_size(&tensor)?;
                if tensor.raw.len() as u64 != expected_bytes {
                    return Err(format!(
                        "Tensor '{}' has {} raw bytes, expected {expected_bytes}",
                        tensor.name,
                        tensor.raw.len()
                    ));
                }
                let values = tensor.to_f32()?;
                if values.len() != expected_elems {
                    return Err(format!(
                        "Tensor '{}' decoded {} values, expected {expected_elems} for shape {:?}",
                        tensor.name,
                        values.len(),
                        tensor.shape
                    ));
                }
                out_tensors.push(TensorData::from_f32(tensor.name, tensor.shape, &values));
                converted_count += 1;
            }
            GgufType::Plain(dtype) => {
                let expected_bytes = expected_elems
                    .checked_mul(dtype.size_bytes())
                    .ok_or_else(|| format!("Tensor '{}' byte length overflow", tensor.name))?;
                if tensor.raw.len() != expected_bytes {
                    return Err(format!(
                        "Tensor '{}' has {} raw bytes, expected {expected_bytes} for {:?} shape {:?}",
                        tensor.name,
                        tensor.raw.len(),
                        dtype,
                        tensor.shape
                    ));
                }
                out_tensors.push(TensorData {
                    name: tensor.name,
                    dtype: dtype.clone(),
                    shape: tensor.shape,
                    raw: tensor.raw,
                });
            }
        }
    }

    let tensor_count = out_tensors.len();
    let bytes_written = write_safetensors(output, &out_tensors, None)?;

    Ok(GgufConversionSummary {
        tensor_count,
        converted_count,
        bytes_written,
    })
}

/// Parse a `.gguf` file from disk.
pub fn read_gguf(path: &Path) -> Result<GgufFile, String> {
    let bytes = fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    parse_gguf(&bytes)
}

/// Parse a `.gguf` file held in memory.
pub fn parse_gguf(bytes: &[u8]) -> Result<GgufFile, String> {
    let mut cur = Cursor { bytes, pos: 0 };
    if cur.take(4)? != MAGIC {
        return Err("Invalid GGUF file: wrong magic".into());
    }
    let version = cur.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!(
            "Unsupported GGUF version {version}: expected 2 or 3, little-endian"
        ));
    }
    let tensor_count = cur.u64()?;
    let kv_count = cur.u64()?;

    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = cur.string()?;
        let value_type = cur.u32()?;
        let value = cur.value(value_type)?;
        if metadata.insert(key.clone(), value).is_some() {
            return Err(format!("Duplicate GGUF metadata key '{key}'"));
        }
    }

    let alignment = match metadata.get("general.alignment") {
        None => DEFAULT_ALIGNMENT,
        Some(MetaValue::U32(a)) if a.is_power_of_two() => u64::from(*a),
        Some(other) => return Err(format!("Invalid general.alignment {other:?}")),
    };

    let mut names = HashSet::new();
    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let tensor = cur.tensor_info()?;
        if !names.insert(tensor.name.clone()) {
            return Err(format!("Duplicate GGUF tensor '{}'", tensor.name));
        }
        tensors.push(tensor);
    }

    // Tensor data starts at the next aligned position after the descriptors.
    let data_start = align_up(cur.pos as u64, alignment)?;
    let data = usize::try_from(data_start)
        .ok()
        .and_then(|start| bytes.get(start..))
        .unwrap_or_default();

    let mut expected = 0_u64;
    for t in &mut tensors {
        // llama.cpp refuses gaps and overlaps too, so an aligned offset is not enough.
        if t.offset != expected {
            return Err(format!(
                "Tensor '{}' is at offset {}, expected {expected} (alignment {alignment})",
                t.name, t.offset
            ));
        }
        let size = data_size(t)?;
        let end = expected
            .checked_add(size)
            .ok_or_else(|| format!("Tensor '{}' is too large", t.name))?;
        t.raw = usize::try_from(expected)
            .ok()
            .zip(usize::try_from(end).ok())
            .and_then(|(start, end)| data.get(start..end))
            .ok_or_else(|| {
                format!(
                    "Tensor '{}' needs {size} bytes at offset {expected}, past the end of the file",
                    t.name
                )
            })?
            .to_vec();
        expected = align_up(end, alignment)?;
    }

    Ok(GgufFile {
        version,
        alignment,
        metadata,
        tensors,
    })
}

/// Bytes a tensor occupies, without the padding after it.
fn data_size(t: &GgufTensor) -> Result<u64, String> {
    let (block_len, block_bytes) = t.dtype.block();
    // Blocks never span rows, so the row length has to be a whole number of blocks.
    let row = t.shape.last().copied().unwrap_or(1);
    if row % block_len != 0 {
        return Err(format!(
            "Tensor '{}' has rows of {row} values, not a multiple of {block_len}",
            t.name
        ));
    }
    t.shape
        .iter()
        .try_fold(1_u64, |n, &d| n.checked_mul(d as u64))
        .and_then(|n| (n / block_len as u64).checked_mul(block_bytes as u64))
        .ok_or_else(|| format!("Tensor '{}' is too large", t.name))
}

fn align_up(pos: u64, alignment: u64) -> Result<u64, String> {
    pos.checked_next_multiple_of(alignment)
        .ok_or_else(|| "GGUF offset overflow".to_string())
}

/// Bounds-checked little-endian reads.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        let slice = self
            .pos
            .checked_add(len)
            .and_then(|end| self.bytes.get(self.pos..end))
            .ok_or_else(|| format!("Truncated GGUF file at byte {}", self.pos))?;
        self.pos += len;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        Ok(self.take(N)?.try_into().expect("take returns N bytes"))
    }

    fn u32(&mut self) -> Result<u32, String> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, String> {
        self.array().map(u64::from_le_bytes)
    }

    fn string(&mut self) -> Result<String, String> {
        let start = self.pos;
        let len = usize::try_from(self.u64()?).map_err(|e| e.to_string())?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| format!("Invalid UTF-8 in GGUF string at byte {start}: {e}"))
    }

    fn value(&mut self, value_type: u32) -> Result<MetaValue, String> {
        Ok(match value_type {
            0 => MetaValue::U8(self.array().map(u8::from_le_bytes)?),
            1 => MetaValue::I8(self.array().map(i8::from_le_bytes)?),
            2 => MetaValue::U16(self.array().map(u16::from_le_bytes)?),
            3 => MetaValue::I16(self.array().map(i16::from_le_bytes)?),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.array().map(i32::from_le_bytes)?),
            6 => MetaValue::F32(self.array().map(f32::from_le_bytes)?),
            7 => match self.array::<1>()? {
                [0] => MetaValue::Bool(false),
                [1] => MetaValue::Bool(true),
                [other] => return Err(format!("Invalid GGUF bool {other}")),
            },
            8 => MetaValue::String(self.string()?),
            9 => {
                let item_type = self.u32()?;
                if item_type == 9 {
                    return Err("Nested GGUF arrays are not supported".into());
                }
                let len = self.u64()?;
                // Not preallocated: `len` comes from the file and may be nonsense.
                let mut items = Vec::new();
                for _ in 0..len {
                    items.push(self.value(item_type)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.array().map(i64::from_le_bytes)?),
            12 => MetaValue::F64(self.array().map(f64::from_le_bytes)?),
            other => return Err(format!("Unknown GGUF metadata type {other}")),
        })
    }

    /// Read one tensor descriptor. `raw` is filled in once the data section is known.
    fn tensor_info(&mut self) -> Result<GgufTensor, String> {
        let name = self.string()?;
        let n_dims = self.u32()?;
        if n_dims > MAX_DIMS {
            return Err(format!("Tensor '{name}' has {n_dims} dimensions"));
        }
        let mut shape = Vec::new();
        for _ in 0..n_dims {
            shape.push(usize::try_from(self.u64()?).map_err(|e| e.to_string())?);
        }
        shape.reverse();
        let type_id = self.u32()?;
        let dtype = GgufType::from_id(type_id)
            .ok_or_else(|| format!("Unsupported ggml type {type_id} on tensor '{name}'"))?;
        Ok(GgufTensor {
            name,
            dtype,
            shape,
            offset: self.u64()?,
            raw: Vec::new(),
        })
    }
}
