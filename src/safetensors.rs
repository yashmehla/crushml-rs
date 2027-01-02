//! Pure-Rust `.safetensors` binary reader and writer with optional memory mapping.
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
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::atomic_file::AtomicFile;

/// Supported safetensors element data types.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    /// 8-bit float with 4 exponent bits (`float8_e4m3fn`): no infinities.
    F8E4M3,
    /// 8-bit float with 5 exponent bits, with infinities and NaN as in IEEE 754.
    F8E5M2,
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
            DType::F8E4M3 => "F8_E4M3",
            DType::F8E5M2 => "F8_E5M2",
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

    /// Whether the sweep quantizes tensors of this type. FP8 is already one byte
    /// per value, so it is not listed and is copied through unchanged.
    pub fn is_float(&self) -> bool {
        matches!(self, DType::F64 | DType::F32 | DType::F16 | DType::BF16)
    }

    pub(crate) fn size_bytes(&self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::F8E4M3 | Self::F8E5M2 | Self::I8 | Self::U8 | Self::BOOL => 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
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
        decode_f32(&self.dtype, &self.name, &self.raw)
    }

    /// Number of elements inferred from `shape`.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Decode one `F8_E4M3` byte (exponent bias 7). Only `S.1111.111` is NaN, and
/// there are no infinities, so the largest value is 448.
pub(crate) fn f8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((byte >> 3) & 0x0f);
    let mantissa = f32::from(byte & 0x07);
    match (exponent, byte & 0x07) {
        (0, _) => sign * mantissa / 8.0 * 2f32.powi(-6),
        (15, 7) => f32::NAN.copysign(sign),
        _ => sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7),
    }
}

/// Decode one `F8_E5M2` byte (exponent bias 15), with IEEE 754 infinities and NaN.
pub(crate) fn f8_e5m2_to_f32(byte: u8) -> f32 {
    // E5M2 is the high byte of an F16 with the same exponent layout.
    f16::from_bits(u16::from(byte) << 8).to_f32()
}

/// Decode raw tensor bytes into `Vec<f32>` for supported floating-point and byte-int dtypes.
pub(crate) fn decode_f32(dtype: &DType, name: &str, raw: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        DType::F64 => Ok(raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect()),
        DType::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        DType::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        DType::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        DType::F8E4M3 => Ok(raw.iter().map(|&b| f8_e4m3_to_f32(b)).collect()),
        DType::F8E5M2 => Ok(raw.iter().map(|&b| f8_e5m2_to_f32(b)).collect()),
        DType::I8 => Ok(raw.iter().map(|&b| (b as i8) as f32).collect()),
        DType::U8 => Ok(raw.iter().map(|&b| b as f32).collect()),
        DType::I64
        | DType::I32
        | DType::I16
        | DType::U64
        | DType::U32
        | DType::U16
        | DType::BOOL => Err(format!("Tensor '{name}' has non-float dtype {dtype:?}")),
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

enum ReaderBackend {
    File(File),
    Mmap(Mmap),
}

fn parse_header_len(len_bytes: [u8; 8], file_len: u64) -> Result<(usize, u64), String> {
    let header_len = u64::from_le_bytes(len_bytes);
    let header_end = 8u64
        .checked_add(header_len)
        .ok_or_else(|| "Safetensors header length overflow".to_string())?;
    if header_end > file_len {
        return Err("Invalid safetensors file: truncated header".into());
    }
    let header_len_usize = usize::try_from(header_len)
        .map_err(|_| "Safetensors header length overflow".to_string())?;
    Ok((header_len_usize, header_end))
}

struct ParsedHeader {
    tensors: Vec<TensorInfo>,
    metadata: BTreeMap<String, String>,
    offsets: Vec<u64>,
}

fn parse_header_entries(
    header: &[u8],
    header_end: u64,
    file_len: u64,
) -> Result<ParsedHeader, String> {
    let header_str = std::str::from_utf8(header)
        .map_err(|e| format!("Invalid UTF-8 safetensors header: {e}"))?;
    let raw_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(header_str).map_err(|e| format!("Malformed JSON header: {e}"))?;

    let payload_len = file_len
        .checked_sub(header_end)
        .ok_or_else(|| "Invalid safetensors file: truncated header".to_string())?;
    let mut tensors = Vec::new();
    let mut metadata = BTreeMap::new();
    let mut offsets = Vec::new();
    let mut spans: Vec<(u64, u64, String)> = Vec::new();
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
            "F8_E4M3" => DType::F8E4M3,
            "F8_E5M2" => DType::F8E5M2,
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
        if end < start || end > payload_len {
            return Err(format!("Out-of-bounds offsets for tensor '{name}'"));
        }
        let elem_count = entry.shape.iter().try_fold(1u64, |acc, &dim| {
            u64::try_from(dim)
                .ok()
                .and_then(|d| acc.checked_mul(d))
                .ok_or_else(|| format!("Shape overflow for tensor '{name}': {:?}", entry.shape))
        })?;
        let expected_bytes = elem_count
            .checked_mul(dtype.size_bytes() as u64)
            .ok_or_else(|| {
                format!(
                    "Shape byte count overflow for tensor '{name}': {:?}",
                    entry.shape
                )
            })?;
        let actual_bytes = end - start;
        if actual_bytes != expected_bytes {
            return Err(format!(
                "Shape byte count mismatch for tensor '{name}': shape {:?} ({}) expects {expected_bytes} bytes, got {actual_bytes} bytes",
                entry.shape,
                dtype.as_str()
            ));
        }
        let abs_offset = header_end
            .checked_add(start)
            .ok_or_else(|| format!("Offset overflow for tensor '{name}'"))?;
        let byte_len = usize::try_from(actual_bytes)
            .map_err(|_| format!("Tensor '{name}' size overflows platform pointer width"))?;
        if end > start {
            spans.push((start, end, name.clone()));
        }
        offsets.push(abs_offset);
        tensors.push(TensorInfo::new(name, dtype, entry.shape, byte_len));
    }
    spans.sort_unstable_by_key(|&(start, end, _)| (start, end));
    for pair in spans.windows(2) {
        let (prev_start, prev_end, ref prev_name) = pair[0];
        let (curr_start, curr_end, ref curr_name) = pair[1];
        if curr_start < prev_end {
            return Err(format!(
                "Overlapping data_offsets between tensor '{prev_name}' ([{prev_start}, {prev_end}]) and tensor '{curr_name}' ([{curr_start}, {curr_end}])"
            ));
        }
    }
    Ok(ParsedHeader {
        tensors,
        metadata,
        offsets,
    })
}

// Keep the strict scan memory bounded even for very large tensors. This size
// is a multiple of every supported floating-point element width.
const HEALTH_SCAN_CHUNK_BYTES: usize = 64 * 1024;

/// Classify native IEEE encodings without narrowing F64 to F32 or allocating
/// decoded values. After removing the sign bit, infinity is the smallest
/// non-finite bit pattern; all larger patterns are NaNs.
fn count_ieee_non_finite(
    bits: impl Iterator<Item = u64>,
    magnitude_mask: u64,
    infinity: u64,
) -> (u64, u64) {
    let mut nan = 0;
    let mut inf = 0;
    for bits in bits {
        match (bits & magnitude_mask).cmp(&infinity) {
            std::cmp::Ordering::Greater => nan += 1,
            std::cmp::Ordering::Equal => inf += 1,
            std::cmp::Ordering::Less => {}
        }
    }
    (nan, inf)
}

fn count_non_finite(dtype: &DType, raw: &[u8]) -> (u64, u64) {
    match dtype {
        DType::F64 => count_ieee_non_finite(
            raw.chunks_exact(8)
                .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap())),
            0x7fff_ffff_ffff_ffff,
            0x7ff0_0000_0000_0000,
        ),
        DType::F32 => count_ieee_non_finite(
            raw.chunks_exact(4)
                .map(|bytes| u64::from(u32::from_le_bytes(bytes.try_into().unwrap()))),
            0x7fff_ffff,
            0x7f80_0000,
        ),
        DType::F16 | DType::BF16 => count_ieee_non_finite(
            raw.chunks_exact(2)
                .map(|bytes| u64::from(u16::from_le_bytes(bytes.try_into().unwrap()))),
            0x7fff,
            if *dtype == DType::F16 { 0x7c00 } else { 0x7f80 },
        ),
        DType::F8E4M3 => {
            // E4M3FN has no infinities. Only S.1111.111 represents NaN.
            (
                raw.iter().filter(|&&byte| byte & 0x7f == 0x7f).count() as u64,
                0,
            )
        }
        DType::F8E5M2 => count_ieee_non_finite(raw.iter().map(|&byte| u64::from(byte)), 0x7f, 0x7c),
        _ => (0, 0),
    }
}

/// A `.safetensors` file whose header is parsed and whose tensors are read one at a time.
///
/// By default, [`SafetensorsReader::open`] streams tensors from disk with standard file I/O.
/// [`SafetensorsReader::open_mmap`] provides an optional read-only memory-mapped backend.
pub struct SafetensorsReader {
    backend: ReaderBackend,
    path: PathBuf,
    /// Tensors in name order.
    pub tensors: Vec<TensorInfo>,
    /// File-level `__metadata__` header entries, if any.
    pub metadata: BTreeMap<String, String>,
    /// File position of each tensor's data, parallel to `tensors`.
    offsets: Vec<u64>,
}

impl SafetensorsReader {
    /// Open a `.safetensors` file using buffered seek/read streaming I/O.
    pub fn open(path: &Path) -> Result<Self, String> {
        let fail = |e: std::io::Error| format!("Failed to read {}: {e}", path.display());
        let mut file = File::open(path).map_err(fail)?;
        let file_len = file.metadata().map_err(fail)?.len();
        if file_len < 8 {
            return Err("Invalid safetensors file: shorter than 8-byte header length".into());
        }
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes).map_err(fail)?;
        let (header_len, header_end) = parse_header_len(len_bytes, file_len)?;

        let mut header = vec![0u8; header_len];
        file.read_exact(&mut header).map_err(fail)?;
        let parsed = parse_header_entries(&header, header_end, file_len)?;
        Ok(Self {
            backend: ReaderBackend::File(file),
            path: path.to_path_buf(),
            tensors: parsed.tensors,
            metadata: parsed.metadata,
            offsets: parsed.offsets,
        })
    }

    /// Open a `.safetensors` file using a read-only memory map via `memmap2`.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the underlying file is not modified or truncated
    /// by any process for the lifetime of the returned [`SafetensorsReader`].
    /// Read-only mappings and keeping the `File` handle open do not prevent external
    /// mutation across all platforms; violating this invariant causes undefined behavior
    /// (`SIGBUS` on Unix or a page-error exception on Windows). See [`memmap2::Mmap::map`].
    pub unsafe fn open_mmap(path: &Path) -> Result<Self, String> {
        let fail = |e: std::io::Error| format!("Failed to read {}: {e}", path.display());
        let file = File::open(path).map_err(fail)?;
        let file_len = file.metadata().map_err(fail)?.len();
        if file_len < 8 {
            return Err("Invalid safetensors file: shorter than 8-byte header length".into());
        }

        // SAFETY: Caller upholds the `open_mmap` contract that the backing file is
        // not modified or truncated while this `Mmap` remains alive. `file_len >= 8`
        // prevents mapping an empty file.
        let mmap = unsafe { Mmap::map(&file) }.map_err(fail)?;
        let mapped_len = mmap.len() as u64;
        let len_bytes: [u8; 8] = mmap
            .get(0..8)
            .ok_or_else(|| {
                "Invalid safetensors file: shorter than 8-byte header length".to_string()
            })?
            .try_into()
            .unwrap();
        let (_, header_end) = parse_header_len(len_bytes, mapped_len)?;
        let header_end_usize = usize::try_from(header_end)
            .map_err(|_| "Safetensors header length overflow".to_string())?;
        let header = mmap
            .get(8..header_end_usize)
            .ok_or_else(|| "Invalid safetensors file: truncated header".to_string())?;
        let parsed = parse_header_entries(header, header_end, mapped_len)?;
        Ok(Self {
            backend: ReaderBackend::Mmap(mmap),
            path: path.to_path_buf(),
            tensors: parsed.tensors,
            metadata: parsed.metadata,
            offsets: parsed.offsets,
        })
    }

    fn tensor_location<'a>(
        tensors: &'a [TensorInfo],
        offsets: &[u64],
        index: usize,
    ) -> Result<(&'a TensorInfo, u64), String> {
        let info = tensors.get(index).ok_or_else(|| {
            format!(
                "Tensor index {index} out of bounds (count: {})",
                tensors.len()
            )
        })?;
        let offset = *offsets.get(index).ok_or_else(|| {
            format!(
                "Tensor offset index {index} out of bounds (count: {})",
                offsets.len()
            )
        })?;
        Ok((info, offset))
    }

    fn mapped_slice<'a>(
        mmap: &'a Mmap,
        info: &TensorInfo,
        offset: u64,
    ) -> Result<&'a [u8], String> {
        let start = usize::try_from(offset)
            .map_err(|_| format!("Offset overflow for tensor '{}'", info.name))?;
        let end = start
            .checked_add(info.byte_len)
            .ok_or_else(|| format!("Offset overflow for tensor '{}'", info.name))?;
        mmap.get(start..end)
            .ok_or_else(|| format!("Out-of-bounds offsets for tensor '{}'", info.name))
    }

    /// Pass the raw bytes of `tensors[index]` to `f`.
    ///
    /// For the memory-mapped backend, this borrows directly from the mapped pages
    /// without allocating or copying a `Vec<u8>`. For the streaming file backend,
    /// this reads the tensor payload into a temporary buffer for the call.
    pub fn with_tensor_bytes<R>(
        &mut self,
        index: usize,
        f: impl FnOnce(&TensorInfo, &[u8]) -> Result<R, String>,
    ) -> Result<R, String> {
        let (info, offset) = Self::tensor_location(&self.tensors, &self.offsets, index)?;
        match &mut self.backend {
            ReaderBackend::File(file) => {
                let mut raw = vec![0u8; info.byte_len];
                file.seek(SeekFrom::Start(offset))
                    .and_then(|_| file.read_exact(&mut raw))
                    .map_err(|e| format!("Failed to read {}: {e}", self.path.display()))?;
                f(info, &raw)
            }
            ReaderBackend::Mmap(mmap) => {
                let raw = Self::mapped_slice(mmap, info, offset)?;
                f(info, raw)
            }
        }
    }

    /// Scan a floating-point tensor in aligned chunks, reusing the caller's buffer.
    fn scan_non_finite(&mut self, index: usize, buffer: &mut [u8]) -> Result<(u64, u64), String> {
        let (info, offset) = Self::tensor_location(&self.tensors, &self.offsets, index)?;
        match &mut self.backend {
            ReaderBackend::File(file) => {
                let fail = |e: std::io::Error| {
                    format!(
                        "Failed to read tensor '{}' in {}: {e}",
                        info.name,
                        self.path.display()
                    )
                };
                file.seek(SeekFrom::Start(offset)).map_err(fail)?;
                let mut remaining = info.byte_len;
                let mut nan = 0;
                let mut inf = 0;
                while remaining > 0 {
                    let len = remaining.min(buffer.len());
                    let chunk = &mut buffer[..len];
                    file.read_exact(chunk).map_err(fail)?;
                    let (chunk_nan, chunk_inf) = count_non_finite(&info.dtype, chunk);
                    nan += chunk_nan;
                    inf += chunk_inf;
                    remaining -= len;
                }
                Ok((nan, inf))
            }
            ReaderBackend::Mmap(mmap) => {
                let raw = Self::mapped_slice(mmap, info, offset)?;
                Ok(count_non_finite(&info.dtype, raw))
            }
        }
    }

    /// Size of this `.safetensors` file on disk.
    pub(crate) fn size_bytes(&self) -> Result<u64, String> {
        match &self.backend {
            ReaderBackend::File(file) => file
                .metadata()
                .map(|m| m.len())
                .map_err(|e| format!("Cannot read size of {}: {e}", self.path.display())),
            ReaderBackend::Mmap(mmap) => Ok(mmap.len() as u64),
        }
    }

    /// Read the data of `tensors[index]` into an owned [`TensorData`].
    pub fn read(&mut self, index: usize) -> Result<TensorData, String> {
        let (info, offset) = Self::tensor_location(&self.tensors, &self.offsets, index)?;
        let raw = match &mut self.backend {
            ReaderBackend::File(file) => {
                let mut buf = vec![0u8; info.byte_len];
                file.seek(SeekFrom::Start(offset))
                    .and_then(|_| file.read_exact(&mut buf))
                    .map_err(|e| format!("Failed to read {}: {e}", self.path.display()))?;
                buf
            }
            ReaderBackend::Mmap(mmap) => Self::mapped_slice(mmap, info, offset)?.to_vec(),
        };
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
    /// that contains `model.safetensors.index.json` using streaming file I/O.
    pub fn open(path: &Path) -> Result<Self, String> {
        // SAFETY: `mmap` is `false`, so no file-backed memory mapping is created.
        unsafe { Self::open_with_mode(path, false) }
    }

    /// Open a `.safetensors` file, a `*.index.json` shard index, or a directory
    /// that contains `model.safetensors.index.json` using read-only memory mapping.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the underlying `.safetensors` file (or every shard
    /// referenced by the index) is not modified or truncated by any process for the
    /// lifetime of the returned [`CheckpointReader`]. See [`SafetensorsReader::open_mmap`].
    pub unsafe fn open_mmap(path: &Path) -> Result<Self, String> {
        // SAFETY: Caller upholds the `CheckpointReader::open_mmap` contract for all shards.
        unsafe { Self::open_with_mode(path, true) }
    }

    /// # Safety
    ///
    /// When `mmap` is `true`, the caller must uphold [`SafetensorsReader::open_mmap`]
    /// for the file or every shard referenced by the index.
    unsafe fn open_with_mode(path: &Path, mmap: bool) -> Result<Self, String> {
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
            return unsafe { Self::open_sharded(path, mmap) };
        }
        let reader = if mmap {
            unsafe { SafetensorsReader::open_mmap(&path)? }
        } else {
            SafetensorsReader::open(&path)?
        };
        Ok(Self {
            path,
            tensors: reader.tensors.clone(),
            metadata: reader.metadata.clone(),
            locations: (0..reader.tensors.len()).map(|i| (0, i)).collect(),
            shards: vec![reader],
        })
    }

    /// # Safety
    ///
    /// When `mmap` is `true`, the caller must uphold [`SafetensorsReader::open_mmap`]
    /// for every shard referenced by the index.
    unsafe fn open_sharded(path: PathBuf, mmap: bool) -> Result<Self, String> {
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
            let shard_path = path.with_file_name(file);
            let shard = if mmap {
                unsafe { SafetensorsReader::open_mmap(&shard_path) }
            } else {
                SafetensorsReader::open(&shard_path)
            }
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
        self.shards.iter().map(SafetensorsReader::size_bytes).sum()
    }

    /// Pass the raw bytes of `tensors[index]` to `f`.
    ///
    /// For memory-mapped checkpoints, this borrows directly from the mapped pages
    /// without allocating or copying a `Vec<u8>`.
    pub fn with_tensor_bytes<R>(
        &mut self,
        index: usize,
        f: impl FnOnce(&TensorInfo, &[u8]) -> Result<R, String>,
    ) -> Result<R, String> {
        let &(shard, position) = self.locations.get(index).ok_or_else(|| {
            format!(
                "Tensor index {index} out of bounds (count: {})",
                self.locations.len()
            )
        })?;
        self.shards
            .get_mut(shard)
            .ok_or_else(|| format!("Shard index {shard} out of bounds"))?
            .with_tensor_bytes(position, f)
    }

    /// Check every floating-point payload and report empty tensors of any dtype.
    /// Tensors are visited in name order, across all shards, independently of display limits.
    pub fn scan_health(&mut self) -> Result<CheckpointHealth, String> {
        let mut health = CheckpointHealth {
            passed: true,
            nan_count: 0,
            inf_count: 0,
            empty_tensor_count: 0,
            offending_tensors: Vec::new(),
        };
        let mut buffer = vec![0; HEALTH_SCAN_CHUNK_BYTES];
        for (index, info) in self.tensors.iter().enumerate() {
            // The validated header guarantees byte_len == 0 iff the shape has zero elements.
            // Scalars (shape []) have one element and are not empty.
            let empty = info.byte_len == 0;
            let (nan_count, inf_count) = if !empty
                && (info.dtype.is_float() || matches!(info.dtype, DType::F8E4M3 | DType::F8E5M2))
            {
                let (shard, position) = self.locations[index];
                self.shards[shard].scan_non_finite(position, &mut buffer)?
            } else {
                (0, 0)
            };
            if empty || nan_count != 0 || inf_count != 0 {
                health.nan_count += nan_count;
                health.inf_count += inf_count;
                health.empty_tensor_count += usize::from(empty);
                health.offending_tensors.push(TensorHealthIssue {
                    name: info.name.clone(),
                    dtype: info.dtype.as_str().to_owned(),
                    nan_count,
                    inf_count,
                    empty,
                });
            }
        }
        health.passed = health.offending_tensors.is_empty();
        Ok(health)
    }

    /// Read the data of `tensors[index]`.
    pub fn read(&mut self, index: usize) -> Result<TensorData, String> {
        let &(shard, position) = self.locations.get(index).ok_or_else(|| {
            format!(
                "Tensor index {index} out of bounds (count: {})",
                self.locations.len()
            )
        })?;
        self.shards
            .get_mut(shard)
            .ok_or_else(|| format!("Shard index {shard} out of bounds"))?
            .read(position)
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

/// Encode exactly the same padded header used by the writer, with checked offsets.
/// Returns header bytes (excluding the 8-byte prefix) and total payload bytes.
pub(crate) fn encode_safetensors_header(
    tensors: &[TensorInfo],
    metadata: Option<BTreeMap<String, String>>,
) -> Result<(Vec<u8>, u64), String> {
    let mut header_map: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    if let Some(meta) = metadata {
        header_map.insert(
            "__metadata__".to_string(),
            serde_json::to_value(meta).map_err(|e| e.to_string())?,
        );
    }

    let mut end = 0u64;
    for t in tensors {
        let start = end;
        let bytes = u64::try_from(t.byte_len)
            .map_err(|_| format!("Byte length overflow for tensor '{}'", t.name))?;
        end = end
            .checked_add(bytes)
            .ok_or_else(|| "Output payload byte count overflow".to_string())?;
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

    Ok((header_bytes, end))
}

/// Writes a `.safetensors` file one tensor at a time.
///
/// The header goes first, so every tensor is declared up front; the data then
/// has to arrive in the same order. The file appears under its name once
/// [`SafetensorsWriter::finish`] succeeds. Before that it has a temporary name, and
/// dropping the writer deletes it.
pub struct SafetensorsWriter {
    out: BufWriter<AtomicFile>,
    path: PathBuf,
    size: u64,
    written: u64,
}

impl SafetensorsWriter {
    /// Start a file that replaces `path` if it exists.
    pub fn create(
        path: &Path,
        tensors: &[TensorInfo],
        metadata: Option<BTreeMap<String, String>>,
    ) -> Result<Self, String> {
        let fail = |e: std::io::Error| format!("Failed to write {}: {e}", path.display());
        let file = AtomicFile::create(path).map_err(fail)?;
        Self::create_with_file(file, path, tensors, metadata)
    }

    /// Start a new `.safetensors` file, failing if `path` already exists.
    ///
    /// A file that appears at `path` before [`SafetensorsWriter::finish`] is not
    /// overwritten either: then `finish` fails.
    pub(crate) fn create_new(
        path: &Path,
        tensors: &[TensorInfo],
        metadata: Option<BTreeMap<String, String>>,
    ) -> Result<Self, String> {
        let fail = |e: std::io::Error| format!("Failed to write {}: {e}", path.display());
        let file = AtomicFile::create_new(path).map_err(fail)?;
        Self::create_with_file(file, path, tensors, metadata)
    }

    fn create_with_file(
        file: AtomicFile,
        path: &Path,
        tensors: &[TensorInfo],
        metadata: Option<BTreeMap<String, String>>,
    ) -> Result<Self, String> {
        let (header_bytes, payload_bytes) = encode_safetensors_header(tensors, metadata)?;
        let header_size = 8u64
            .checked_add(header_bytes.len() as u64)
            .ok_or_else(|| "Output header byte count overflow".to_string())?;
        let size = header_size
            .checked_add(payload_bytes)
            .ok_or_else(|| "Output file byte count overflow".to_string())?;
        let fail = |e: std::io::Error| format!("Failed to write {}: {e}", path.display());
        let mut out = BufWriter::new(file);
        out.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .and_then(|_| out.write_all(&header_bytes))
            .map_err(fail)?;
        Ok(Self {
            out,
            path: path.to_path_buf(),
            size,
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

    /// Complete the file, move it into place and return its size in bytes.
    pub fn finish(self) -> Result<u64, String> {
        if self.written != self.size {
            return Err(format!(
                "Failed to write {}: {} bytes written, {} declared",
                self.path.display(),
                self.written,
                self.size
            ));
        }
        self.out
            .into_inner()
            .map_err(|e| e.into_error())
            .and_then(AtomicFile::persist)
            .map_err(|e| format!("Failed to write {}: {e}", self.path.display()))?;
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

/// Default number of largest tensors returned by [`inspect_safetensors`].
pub const DEFAULT_INSPECT_TOP_TENSORS: usize = 10;

/// Sort order for tensors returned by [`inspect_safetensors_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InspectSort {
    /// Largest byte size first (name ascending on ties).
    #[default]
    Size,
    /// Largest parameter count first (byte size descending, name ascending on ties).
    Params,
    /// Lexicographical tensor name order (ascending).
    Name,
}

/// Aggregate tensor count, parameters, and byte footprint for one data type.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DTypeSummary {
    pub dtype: String,
    pub tensor_count: usize,
    pub params: u64,
    pub bytes: u64,
}

/// Header-only summary for a single tensor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectedTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub params: u64,
    pub bytes: u64,
}

/// Header-only summary of a `.safetensors` file or sharded checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointSummary {
    pub tensor_count: usize,
    pub total_params: u64,
    pub total_bytes: u64,
    pub dtype_totals: Vec<DTypeSummary>,
    pub top_tensors: Vec<InspectedTensor>,
}

/// Health problem detected in one tensor by a strict payload scan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorHealthIssue {
    pub name: String,
    pub dtype: String,
    pub nan_count: u64,
    pub inf_count: u64,
    pub empty: bool,
}

/// Health-check result across the entire checkpoint. Counts include both signs
/// of infinity; empty tensors are detected for all dtypes (including integers).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointHealth {
    pub passed: bool,
    pub nan_count: u64,
    pub inf_count: u64,
    pub empty_tensor_count: usize,
    pub offending_tensors: Vec<TensorHealthIssue>,
}

/// Strict inspection keeps the ordinary summary fields and adds a health result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrictCheckpointSummary {
    #[serde(flatten)]
    pub summary: CheckpointSummary,
    pub health: CheckpointHealth,
}

/// Inspect the same headers as default inspect, then scan every floating-point
/// payload in bounded chunks and find empty tensors. Unhealthy checkpoints are
/// returned as reports, rather than errors, so callers can serialize them first.
pub fn inspect_safetensors_strict_with_options(
    path: &Path,
    sort: InspectSort,
    top: usize,
) -> Result<StrictCheckpointSummary, String> {
    let mut reader = CheckpointReader::open(path)?;
    let summary = summarize_checkpoint(&reader, sort, top)?;
    let health = reader.scan_health()?;
    Ok(StrictCheckpointSummary { summary, health })
}

/// Inspect checkpoint metadata and tensor headers without reading weight payloads.
pub fn inspect_safetensors(path: &Path) -> Result<CheckpointSummary, String> {
    inspect_safetensors_with_options(path, InspectSort::Size, DEFAULT_INSPECT_TOP_TENSORS)
}

/// Inspect checkpoint metadata and tensor headers with custom sorting and truncation.
///
/// Full-checkpoint aggregates (`tensor_count`, `total_params`, `total_bytes`, and
/// `dtype_totals`) are always computed across every tensor regardless of `top`.
pub fn inspect_safetensors_with_options(
    path: &Path,
    sort: InspectSort,
    top: usize,
) -> Result<CheckpointSummary, String> {
    let reader = CheckpointReader::open(path)?;
    summarize_checkpoint(&reader, sort, top)
}

fn summarize_checkpoint(
    reader: &CheckpointReader,
    sort: InspectSort,
    top: usize,
) -> Result<CheckpointSummary, String> {
    let mut total_params = 0u64;
    let mut total_bytes = 0u64;
    let mut by_dtype: BTreeMap<&'static str, (usize, u64, u64)> = BTreeMap::new();
    let mut tensors = Vec::with_capacity(reader.tensors.len());

    for info in &reader.tensors {
        let params = info
            .shape
            .iter()
            .try_fold(1u64, |acc, &dim| {
                u64::try_from(dim).ok().and_then(|d| acc.checked_mul(d))
            })
            .ok_or_else(|| {
                format!(
                    "Shape overflow for tensor '{}': {:?}",
                    info.name, info.shape
                )
            })?;
        let bytes = u64::try_from(info.byte_len)
            .map_err(|_| format!("Byte length overflow for tensor '{}'", info.name))?;
        total_params = total_params
            .checked_add(params)
            .ok_or_else(|| "Total parameter count overflow".to_string())?;
        total_bytes = total_bytes
            .checked_add(bytes)
            .ok_or_else(|| "Total byte count overflow".to_string())?;

        let dtype_str = info.dtype.as_str();
        let entry = by_dtype.entry(dtype_str).or_insert((0, 0, 0));
        entry.0 += 1;
        entry.1 = entry
            .1
            .checked_add(params)
            .ok_or_else(|| format!("Parameter count overflow for dtype '{dtype_str}'"))?;
        entry.2 = entry
            .2
            .checked_add(bytes)
            .ok_or_else(|| format!("Byte count overflow for dtype '{dtype_str}'"))?;

        tensors.push(InspectedTensor {
            name: info.name.clone(),
            dtype: dtype_str.to_string(),
            shape: info.shape.clone(),
            params,
            bytes,
        });
    }

    let mut dtype_totals: Vec<DTypeSummary> = by_dtype
        .into_iter()
        .map(|(dtype, (tensor_count, params, bytes))| DTypeSummary {
            dtype: dtype.to_string(),
            tensor_count,
            params,
            bytes,
        })
        .collect();
    dtype_totals.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.dtype.cmp(&b.dtype)));

    match sort {
        InspectSort::Size => {
            tensors.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
        }
        InspectSort::Params => {
            tensors.sort_by(|a, b| {
                b.params
                    .cmp(&a.params)
                    .then_with(|| b.bytes.cmp(&a.bytes))
                    .then_with(|| a.name.cmp(&b.name))
            });
        }
        InspectSort::Name => {
            tensors.sort_by(|a, b| a.name.cmp(&b.name));
        }
    }
    tensors.truncate(top);

    Ok(CheckpointSummary {
        tensor_count: reader.tensors.len(),
        total_params,
        total_bytes,
        dtype_totals,
        top_tensors: tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::{SafetensorsWriter, TensorInfo};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_writer_create_new_refuses_existing_file_and_hard_link() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("crushml_create_new_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        let original = dir.join("model.safetensors");
        let hardlink = dir.join("model_link.safetensors");
        fs::write(&original, b"keep-me").unwrap();
        fs::hard_link(&original, &hardlink).unwrap();

        let infos: Vec<TensorInfo> = Vec::new();
        assert!(SafetensorsWriter::create_new(&original, &infos, None).is_err());
        assert!(SafetensorsWriter::create_new(&hardlink, &infos, None).is_err());
        assert_eq!(fs::read(&original).unwrap(), b"keep-me");

        let _ = fs::remove_dir_all(&dir);
    }
}
