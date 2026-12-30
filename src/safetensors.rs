//! Zero-dependency `.safetensors` binary reader and writer.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use half::{bf16, f16};
use serde::{Deserialize, Serialize};

/// Supported safetensors element data types.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    BOOL,
}

impl DType {
    pub fn as_str(&self) -> &'static str {
        match self {
            DType::F64 => "F64",
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::I64 => "I64",
            DType::I32 => "I32",
            DType::I16 => "I16",
            DType::I8 => "I8",
            DType::U64 => "U64",
            DType::U32 => "U32",
            DType::U16 => "U16",
            DType::U8 => "U8",
            DType::BOOL => "BOOL",
        }
    }

    pub fn is_float(&self) -> bool {
        matches!(self, DType::F64 | DType::F32 | DType::F16 | DType::BF16)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// In-memory tensor representation.
#[derive(Debug, Clone)]
pub struct TensorData {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub raw: Vec<u8>,
}

impl TensorData {
    /// Create a tensor from an `f32` slice.
    pub fn from_f32(name: impl Into<String>, shape: Vec<usize>, values: &[f32]) -> Self {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            name: name.into(),
            dtype: DType::F32,
            shape,
            raw,
        }
    }

    /// Decode floating-point raw tensor bytes into `Vec<f32>`.
    pub fn to_f32(&self) -> Result<Vec<f32>, String> {
        match self.dtype {
            DType::F64 => Ok(self
                .raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect()),
            DType::F32 => Ok(self
                .raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            DType::F16 => Ok(self
                .raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            DType::BF16 => Ok(self
                .raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            DType::I8 => Ok(self.raw.iter().map(|&b| (b as i8) as f32).collect()),
            DType::U8 => Ok(self.raw.iter().map(|&b| b as f32).collect()),
            DType::I64
            | DType::I32
            | DType::I16
            | DType::U64
            | DType::U32
            | DType::U16
            | DType::BOOL => Err(format!(
                "Tensor '{}' has non-float dtype {:?}",
                self.name, self.dtype
            )),
        }
    }

    /// Number of elements inferred from `shape`.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Parsed `.safetensors` file including optional `__metadata__` header entries.
#[derive(Debug, Clone)]
pub struct SafetensorsFile {
    pub tensors: Vec<TensorData>,
    pub metadata: BTreeMap<String, String>,
}

/// Parse a `.safetensors` file from disk, returning tensors and any `__metadata__` entries.
pub fn read_safetensors_with_metadata(path: &Path) -> Result<SafetensorsFile, String> {
    let bytes = fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    if bytes.len() < 8 {
        return Err("Invalid safetensors file: shorter than 8-byte header length".into());
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "Safetensors header length overflow".to_string())?;
    if header_end > bytes.len() {
        return Err("Invalid safetensors file: truncated header".into());
    }

    let header_str = std::str::from_utf8(&bytes[8..header_end])
        .map_err(|e| format!("Invalid UTF-8 safetensors header: {e}"))?;
    let raw_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(header_str).map_err(|e| format!("Malformed JSON header: {e}"))?;

    let payload = &bytes[header_end..];
    let mut tensors = Vec::new();
    let mut metadata = BTreeMap::new();
    for (name, val) in raw_map {
        if name == "__metadata__" {
            metadata = serde_json::from_value(val)
                .map_err(|e| format!("Invalid __metadata__ entry: {e}"))?;
            continue;
        }
        let entry: TensorHeaderEntry = serde_json::from_value(val)
            .map_err(|e| format!("Invalid tensor entry '{name}': {e}"))?;
        let dtype = match entry.dtype.as_str() {
            "F64" => DType::F64,
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "I64" => DType::I64,
            "I32" => DType::I32,
            "I16" => DType::I16,
            "I8" => DType::I8,
            "U64" => DType::U64,
            "U32" => DType::U32,
            "U16" => DType::U16,
            "U8" => DType::U8,
            "BOOL" => DType::BOOL,
            other => return Err(format!("Unsupported dtype '{other}' on tensor '{name}'")),
        };
        let [start, end] = entry.data_offsets;
        if end < start || end > payload.len() {
            return Err(format!("Out-of-bounds offsets for tensor '{name}'"));
        }
        tensors.push(TensorData {
            name,
            dtype,
            shape: entry.shape,
            raw: payload[start..end].to_vec(),
        });
    }
    Ok(SafetensorsFile { tensors, metadata })
}

/// Parse a `.safetensors` file from disk.
pub fn read_safetensors(path: &Path) -> Result<Vec<TensorData>, String> {
    read_safetensors_with_metadata(path).map(|file| file.tensors)
}

/// Write tensors into a valid `.safetensors` file and return byte size on disk.
pub fn write_safetensors(
    path: &Path,
    tensors: &[TensorData],
    metadata: Option<BTreeMap<String, String>>,
) -> Result<u64, String> {
    let mut header_map: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    if let Some(meta) = metadata {
        header_map.insert(
            "__metadata__".to_string(),
            serde_json::to_value(meta).map_err(|e| e.to_string())?,
        );
    }

    let mut data_buf = Vec::new();
    for t in tensors {
        let start = data_buf.len();
        data_buf.extend_from_slice(&t.raw);
        let end = data_buf.len();
        let entry = TensorHeaderEntry {
            dtype: t.dtype.as_str().to_string(),
            shape: t.shape.clone(),
            data_offsets: [start, end],
        };
        header_map.insert(
            t.name.clone(),
            serde_json::to_value(entry).map_err(|e| e.to_string())?,
        );
    }

    let mut header_bytes = serde_json::to_vec(&header_map).map_err(|e| e.to_string())?;
    // Align header end to 8 bytes per safetensors spec
    let pad = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.extend(std::iter::repeat(b' ').take(pad));

    let mut out = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data_buf);

    fs::write(path, &out).map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
    Ok(out.len() as u64)
}
