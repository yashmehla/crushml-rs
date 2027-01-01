//! Zero-dependency `.safetensors` binary reader and writer.
//!
//! Build a tensor in memory and read its values back before writing a model.
//!
//! ```
//! use crushml::safetensors::TensorData;
//!
//! let weights = [1.0, -0.5, 0.25, 0.0];
//! let tensor = TensorData::from_f32("layer.weight", vec![2, 2], &weights);
//! assert_eq!(tensor.numel(), 4);
//! assert_eq!(tensor.to_f32().unwrap(), weights);
//! ```

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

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

    pub(crate) fn size_bytes(&self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::BOOL => 1,
        }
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

/// Name, type, shape and payload size of a tensor, without its data.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn new(name: impl Into<String>, dtype: DType, shape: Vec<usize>, byte_len: usize) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
            byte_len,
        }
    }
}

/// Parsed contents of a `.safetensors` file or sharded checkpoint, including `__metadata__`.
#[derive(Debug, Clone)]
pub struct SafetensorsFile {
    pub tensors: Vec<TensorData>,
    pub metadata: BTreeMap<String, String>,
}

/// A `.safetensors` file whose header is parsed and whose tensors are read one at a time.
pub struct SafetensorsReader {
    file: File,
    path: PathBuf,
    /// Tensors in name order.
    pub tensors: Vec<TensorInfo>,
    /// File-level `__metadata__` header entries, if any.
    pub metadata: BTreeMap<String, String>,
    /// File position of each tensor's data, parallel to `tensors`.
    offsets: Vec<u64>,
}

impl SafetensorsReader {
    pub fn open(path: &Path) -> Result<Self, String> {
        let fail = |e: std::io::Error| format!("Failed to read {}: {e}", path.display());
        let mut file = File::open(path).map_err(fail)?;
        let file_len = file.metadata().map_err(fail)?.len();
        if file_len < 8 {
            return Err("Invalid safetensors file: shorter than 8-byte header length".into());
        }
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes).map_err(fail)?;
        let header_len = u64::from_le_bytes(len_bytes);
        let header_end = 8u64
            .checked_add(header_len)
            .ok_or_else(|| "Safetensors header length overflow".to_string())?;
        if header_end > file_len {
            return Err("Invalid safetensors file: truncated header".into());
        }

        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header).map_err(fail)?;
        let header_str = std::str::from_utf8(&header)
            .map_err(|e| format!("Invalid UTF-8 safetensors header: {e}"))?;
        let raw_map: BTreeMap<String, serde_json::Value> =
            serde_json::from_str(header_str).map_err(|e| format!("Malformed JSON header: {e}"))?;

        let payload_len = file_len - header_end;
        let mut tensors = Vec::new();
        let mut metadata = BTreeMap::new();
        let mut offsets = Vec::new();
        for (name, val) in raw_map {
            if name == "__metadata__" {
                metadata = serde_json::from_value(val)
                    .map_err(|e| format!("Invalid '__metadata__' header entry: {e}"))?;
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
            if end < start || end as u64 > payload_len {
                return Err(format!("Out-of-bounds offsets for tensor '{name}'"));
            }
            offsets.push(header_end + start as u64);
            tensors.push(TensorInfo::new(name, dtype, entry.shape, end - start));
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            tensors,
            metadata,
            offsets,
        })
    }

    /// Read the data of `tensors[index]`.
    pub fn read(&mut self, index: usize) -> Result<TensorData, String> {
        let info = &self.tensors[index];
        let mut raw = vec![0u8; info.byte_len];
        self.file
            .seek(SeekFrom::Start(self.offsets[index]))
            .and_then(|_| self.file.read_exact(&mut raw))
            .map_err(|e| format!("Failed to read {}: {e}", self.path.display()))?;
        Ok(TensorData {
            name: info.name.clone(),
            dtype: info.dtype.clone(),
            shape: info.shape.clone(),
            raw,
        })
    }
}

/// Name of the manifest Hugging Face writes next to sharded weights.
const INDEX_FILE_NAME: &str = "model.safetensors.index.json";

#[derive(Deserialize)]
struct ShardIndex {
    /// Tensor name to the file that holds it, relative to the index.
    weight_map: BTreeMap<String, String>,
}

/// A checkpoint stored in one `.safetensors` file or split across several shards.
///
/// Shards are presented as a single list of tensors in name order, the same
/// order an unsharded file has, and are still read one tensor at a time.
pub struct CheckpointReader {
    /// The `.safetensors` file, or the index of a sharded checkpoint.
    path: PathBuf,
    shards: Vec<SafetensorsReader>,
    /// Tensors of all shards in name order.
    pub tensors: Vec<TensorInfo>,
    /// Merged `__metadata__` header entries across shards (first shard wins on key conflict).
    pub metadata: BTreeMap<String, String>,
    /// (shard, position in that shard) of each tensor, parallel to `tensors`.
    locations: Vec<(usize, usize)>,
}

impl CheckpointReader {
    /// Open a `.safetensors` file, a `*.index.json` shard index, or a directory
    /// that contains `model.safetensors.index.json`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let path = if path.is_dir() {
            let index = path.join(INDEX_FILE_NAME);
            if !index.is_file() {
                return Err(format!(
                    "Directory {} does not contain {INDEX_FILE_NAME}",
                    path.display()
                ));
            }
            index
        } else {
            path.to_path_buf()
        };
        if path.to_string_lossy().ends_with(".index.json") {
            return Self::open_sharded(path);
        }
        let reader = SafetensorsReader::open(&path)?;
        Ok(Self {
            path,
            tensors: reader.tensors.clone(),
            metadata: reader.metadata.clone(),
            locations: (0..reader.tensors.len()).map(|i| (0, i)).collect(),
            shards: vec![reader],
        })
    }

    fn open_sharded(path: PathBuf) -> Result<Self, String> {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let index: ShardIndex = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid shard index {}: {e}", path.display()))?;

        let mut names_by_file: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (name, file) in &index.weight_map {
            names_by_file.entry(file).or_default().push(name);
        }

        let mut shards = Vec::with_capacity(names_by_file.len());
        let mut entries = Vec::with_capacity(index.weight_map.len());
        let mut metadata = BTreeMap::new();
        for (file, names) in names_by_file {
            // An index comes with a downloaded model, so it must not reach outside its own folder.
            let inside = Path::new(file)
                .components()
                .all(|c| matches!(c, Component::Normal(_)));
            if !inside || !file.ends_with(".safetensors") {
                return Err(format!(
                    "Shard index {} references '{file}', expected a .safetensors file in the same directory",
                    path.display()
                ));
            }
            let shard = SafetensorsReader::open(&path.with_file_name(file))
                .map_err(|e| format!("Shard '{file}': {e}"))?;
            // Both lists are in name order.
            let mut listed = names.into_iter().peekable();
            for (position, info) in shard.tensors.iter().enumerate() {
                if listed.next_if_eq(&info.name.as_str()).is_none() {
                    // Either the shard lacks the next listed tensor or has one that is not listed.
                    if let Some(missing) = listed.next_if(|name| *name < info.name.as_str()) {
                        return Err(missing_tensor(file, missing));
                    }
                    return Err(format!(
                        "Shard '{file}' contains tensor '{}', but the index does not list it there",
                        info.name
                    ));
                }
                entries.push((info.clone(), (shards.len(), position)));
            }
            if let Some(missing) = listed.next() {
                return Err(missing_tensor(file, missing));
            }
            for (key, value) in &shard.metadata {
                metadata.entry(key.clone()).or_insert_with(|| value.clone());
            }
            shards.push(shard);
        }
        entries.sort_by(|(a, _), (b, _)| a.name.cmp(&b.name));
        let (tensors, locations) = entries.into_iter().unzip();
        Ok(Self {
            path,
            shards,
            tensors,
            metadata,
            locations,
        })
    }

    /// The `.safetensors` file, or the index of a sharded checkpoint.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Size of the weight files on disk, summed over all shards.
    pub fn size_bytes(&self) -> Result<u64, String> {
        self.shards
            .iter()
            .map(|shard| {
                let metadata = shard.file.metadata();
                metadata
                    .map(|m| m.len())
                    .map_err(|e| format!("Cannot read size of {}: {e}", shard.path.display()))
            })
            .sum()
    }

    /// Read the data of `tensors[index]`.
    pub fn read(&mut self, index: usize) -> Result<TensorData, String> {
        let (shard, position) = self.locations[index];
        self.shards[shard].read(position)
    }
}

fn missing_tensor(file: &str, name: &str) -> String {
    format!("Shard '{file}' does not contain tensor '{name}' listed in the index")
}

/// Read a whole checkpoint from disk: a `.safetensors` file, or a sharded one
/// given as its index or directory (see [`CheckpointReader::open`]).
pub fn read_safetensors(path: &Path) -> Result<Vec<TensorData>, String> {
    Ok(read_safetensors_with_metadata(path)?.tensors)
}

/// Read a whole checkpoint along with its `__metadata__` header entries.
pub fn read_safetensors_with_metadata(path: &Path) -> Result<SafetensorsFile, String> {
    let mut reader = CheckpointReader::open(path)?;
    let tensors = (0..reader.tensors.len())
        .map(|i| reader.read(i))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(SafetensorsFile {
        tensors,
        metadata: reader.metadata,
    })
}

/// Writes a `.safetensors` file one tensor at a time.
///
/// The header goes first, so every tensor is declared up front; the data then
/// has to arrive in the same order.
pub struct SafetensorsWriter {
    out: BufWriter<File>,
    path: PathBuf,
    size: u64,
    written: u64,
}

impl SafetensorsWriter {
    pub fn create(
        path: &Path,
        tensors: &[TensorInfo],
        metadata: Option<BTreeMap<String, String>>,
    ) -> Result<Self, String> {
        let mut header_map: BTreeMap<String, serde_json::Value> = BTreeMap::new();
        if let Some(meta) = metadata {
            header_map.insert(
                "__metadata__".to_string(),
                serde_json::to_value(meta).map_err(|e| e.to_string())?,
            );
        }

        let mut end = 0;
        for t in tensors {
            let start = end;
            end += t.byte_len;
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

        let fail = |e: std::io::Error| format!("Failed to write {}: {e}", path.display());
        let mut out = BufWriter::new(File::create(path).map_err(fail)?);
        out.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .and_then(|_| out.write_all(&header_bytes))
            .map_err(fail)?;
        let header_size = 8 + header_bytes.len() as u64;
        Ok(Self {
            out,
            path: path.to_path_buf(),
            size: header_size + end as u64,
            written: header_size,
        })
    }

    /// Append the data of the next declared tensor.
    pub fn push(&mut self, raw: &[u8]) -> Result<(), String> {
        self.written += raw.len() as u64;
        self.out
            .write_all(raw)
            .map_err(|e| format!("Failed to write {}: {e}", self.path.display()))
    }

    /// Flush the file and return its size in bytes.
    pub fn finish(mut self) -> Result<u64, String> {
        self.out
            .flush()
            .map_err(|e| format!("Failed to write {}: {e}", self.path.display()))?;
        if self.written != self.size {
            return Err(format!(
                "Failed to write {}: {} bytes written, {} declared",
                self.path.display(),
                self.written,
                self.size
            ));
        }
        Ok(self.size)
    }
}

/// Write tensors into a valid `.safetensors` file and return byte size on disk.
pub fn write_safetensors(
    path: &Path,
    tensors: &[TensorData],
    metadata: Option<BTreeMap<String, String>>,
) -> Result<u64, String> {
    let infos: Vec<TensorInfo> = tensors
        .iter()
        .map(|t| TensorInfo::new(&t.name, t.dtype.clone(), t.shape.clone(), t.raw.len()))
        .collect();
    let mut writer = SafetensorsWriter::create(path, &infos, metadata)?;
    for t in tensors {
        writer.push(&t.raw)?;
    }
    writer.finish()
}
