use std::collections::BTreeSet;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::atomic_file::AtomicFile;
use crate::gguf_quant::{
    quantize_q4_0, quantize_q4_1, quantize_q5_0, quantize_q8_0, quantize_q8_1,
};
use crate::gguf_reader::{GgufTensor, GgufType, BLOCK_LEN};
use crate::safetensors::{decode_f32, TensorData, TensorInfo};

const ALIGNMENT: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufQuantization {
    Q4_0,
    Q4_1,
    Q5_0,
    Q8_0,
    /// Intermediate GGML dot-product format (type ID 9); not a standard
    /// llama.cpp stored model weight format.
    Q8_1,
}

/// Everything the header says about a tensor, worked out without reading its data.
struct TensorLayout {
    info: TensorInfo,
    stored: GgufType,
    /// Start of the data, counted from the beginning of the tensor data section.
    offset: usize,
    /// Size of the stored data, without padding.
    size: usize,
}

fn align(value: usize) -> Result<usize, String> {
    value
        .checked_add(ALIGNMENT - 1)
        .map(|size| size & !(ALIGNMENT - 1))
        .ok_or_else(|| "GGUF alignment overflow".into())
}

fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    write_u64(out, value.len() as u64);
    out.extend_from_slice(value.as_bytes());
}

fn write_metadata_u32(out: &mut Vec<u8>, key: &str, value: u32) {
    write_string(out, key);
    write_u32(out, 4);
    write_u32(out, value);
}

/// Check a tensor and decide how it is stored: its type and size in bytes.
fn stored_type(
    info: &TensorInfo,
    quantization: GgufQuantization,
) -> Result<(GgufType, usize), String> {
    if info.name.is_empty() || info.name.contains('\0') || info.name.len() > 63 {
        return Err(format!("Invalid GGUF tensor name: {}", info.name));
    }

    if info.shape.is_empty() || info.shape.len() > 4 || info.shape.contains(&0) {
        return Err(format!("Unsupported tensor shape: {}", info.name));
    }

    let elements = info
        .shape
        .iter()
        .try_fold(1usize, |count, &dimension| count.checked_mul(dimension))
        .ok_or_else(|| format!("Tensor size overflow: {}", info.name))?;

    let plain = GgufType::Plain(info.dtype.clone());
    if plain.id().is_none() {
        return Err(format!(
            "Unsupported GGUF data type for tensor '{}': {:?}",
            info.name, info.dtype
        ));
    }

    if elements.checked_mul(info.dtype.size_bytes()) != Some(info.byte_len) {
        return Err(format!("Invalid tensor byte length: {}", info.name));
    }

    let row_size = info.shape[info.shape.len() - 1];
    if !info.dtype.is_float() || info.shape.len() < 2 || row_size % BLOCK_LEN != 0 {
        return Ok((plain, info.byte_len));
    }

    let stored = match quantization {
        GgufQuantization::Q4_0 => GgufType::Q4_0,
        GgufQuantization::Q4_1 => GgufType::Q4_1,
        GgufQuantization::Q5_0 => GgufType::Q5_0,
        GgufQuantization::Q8_0 => GgufType::Q8_0,
        GgufQuantization::Q8_1 => GgufType::Q8_1,
    };
    let (block_len, block_bytes) = stored.block();
    Ok((stored, elements / block_len * block_bytes))
}

/// Lay out the tensors one after the other, each starting at an aligned offset.
fn plan_tensors(
    tensors: &[TensorInfo],
    quantization: GgufQuantization,
) -> Result<Vec<TensorLayout>, String> {
    if tensors.is_empty() {
        return Err("Cannot export an empty tensor list".into());
    }

    let mut names = BTreeSet::new();
    let mut layouts = Vec::with_capacity(tensors.len());
    let mut offset = 0usize;

    for info in tensors {
        if !names.insert(info.name.as_str()) {
            return Err(format!("Duplicate tensor name: {}", info.name));
        }

        let (stored, size) = stored_type(info, quantization)?;
        layouts.push(TensorLayout {
            info: info.clone(),
            stored,
            offset,
            size,
        });
        offset = align(
            offset
                .checked_add(size)
                .ok_or_else(|| "GGUF offset overflow".to_string())?,
        )?;
    }

    Ok(layouts)
}

/// The header and tensor descriptors, padded to where the tensor data starts.
fn encode_header(layouts: &[TensorLayout]) -> Result<Vec<u8>, String> {
    let mut output = Vec::new();

    output.extend_from_slice(b"GGUF");
    write_u32(&mut output, 3);
    write_u64(&mut output, layouts.len() as u64);
    write_u64(&mut output, 2);

    write_metadata_u32(&mut output, "general.alignment", 32);
    write_metadata_u32(&mut output, "general.quantization_version", 2);

    for layout in layouts {
        let info = &layout.info;
        let type_id = layout
            .stored
            .id()
            .ok_or_else(|| format!("Unsupported GGUF data type for tensor '{}'", info.name))?;
        write_string(&mut output, &info.name);
        write_u32(&mut output, info.shape.len() as u32);

        // GGML stores the fastest-changing dimension first.
        for &dimension in info.shape.iter().rev() {
            write_u64(&mut output, dimension as u64);
        }

        write_u32(&mut output, type_id);
        write_u64(&mut output, layout.offset as u64);
    }

    output.resize(align(output.len())?, 0);
    Ok(output)
}

/// Convert the data of one tensor to the type chosen in its layout.
fn encode_data(layout: &TensorLayout, raw: &[u8]) -> Result<Vec<u8>, String> {
    let info = &layout.info;
    if raw.len() != info.byte_len {
        return Err(format!("Invalid tensor byte length: {}", info.name));
    }

    let quantize = match layout.stored {
        GgufType::Q4_0 => quantize_q4_0,
        GgufType::Q4_1 => quantize_q4_1,
        GgufType::Q5_0 => quantize_q5_0,
        GgufType::Q8_0 => quantize_q8_0,
        GgufType::Q8_1 => quantize_q8_1,
        GgufType::Plain(_) => return Ok(raw.to_vec()),
    };
    let data = quantize(&decode_f32(&info.dtype, &info.name, raw)?)?;
    if data.len() != layout.size {
        return Err(format!(
            "Tensor '{}' takes {} bytes, but the header declares {}",
            info.name,
            data.len(),
            layout.size
        ));
    }
    Ok(data)
}

/// Writes a `.gguf` file one tensor at a time.
///
/// The header goes first, so every tensor is declared up front; the data then
/// has to arrive in the same order. The bytes are the same as from [`write_gguf`].
pub struct GgufWriter {
    out: BufWriter<AtomicFile>,
    path: PathBuf,
    layouts: std::vec::IntoIter<TensorLayout>,
    written: u64,
}

impl GgufWriter {
    /// Check every tensor, then start the file and write its header.
    ///
    /// It replaces `path` if that exists, but only once [`GgufWriter::finish`] succeeds.
    /// Before that it has a temporary name, and dropping the writer deletes it.
    pub fn create(
        path: &Path,
        tensors: &[TensorInfo],
        quantization: GgufQuantization,
    ) -> Result<Self, String> {
        let layouts = plan_tensors(tensors, quantization)?;
        let header = encode_header(&layouts)?;

        let fail = |error: std::io::Error| format!("Failed to write {}: {error}", path.display());
        let mut out = BufWriter::new(AtomicFile::create(path).map_err(fail)?);
        out.write_all(&header).map_err(fail)?;

        Ok(Self {
            out,
            path: path.to_path_buf(),
            layouts: layouts.into_iter(),
            written: header.len() as u64,
        })
    }

    /// Append the next declared tensor, given its original data, and return it as stored.
    pub fn push(&mut self, raw: &[u8]) -> Result<GgufTensor, String> {
        let layout = self.layouts.next().ok_or_else(|| {
            format!(
                "Failed to write {}: more tensors than declared",
                self.path.display()
            )
        })?;
        let data = encode_data(&layout, raw)?;
        let padding = align(data.len())? - data.len();

        self.out
            .write_all(&data)
            .and_then(|_| self.out.write_all(&[0; ALIGNMENT][..padding]))
            .map_err(|error| format!("Failed to write {}: {error}", self.path.display()))?;
        self.written += (data.len() + padding) as u64;

        Ok(GgufTensor {
            name: layout.info.name,
            dtype: layout.stored,
            shape: layout.info.shape,
            offset: layout.offset as u64,
            raw: data,
        })
    }

    /// Complete the file, move it into place and return its size in bytes.
    pub fn finish(mut self) -> Result<u64, String> {
        if let Some(missing) = self.layouts.next() {
            return Err(format!(
                "Failed to write {}: no data for tensor '{}'",
                self.path.display(),
                missing.info.name
            ));
        }
        self.out
            .into_inner()
            .map_err(|error| error.into_error())
            .and_then(AtomicFile::persist)
            .map_err(|error| format!("Failed to write {}: {error}", self.path.display()))?;
        Ok(self.written)
    }
}

fn encode_gguf(tensors: &[TensorData], quantization: GgufQuantization) -> Result<Vec<u8>, String> {
    let infos: Vec<TensorInfo> = tensors
        .iter()
        .map(|t| TensorInfo::new(&t.name, t.dtype.clone(), t.shape.clone(), t.raw.len()))
        .collect();
    let layouts = plan_tensors(&infos, quantization)?;
    let mut output = encode_header(&layouts)?;

    for (layout, tensor) in layouts.iter().zip(tensors) {
        output.extend_from_slice(&encode_data(layout, &tensor.raw)?);
        output.resize(align(output.len())?, 0);
    }

    Ok(output)
}

/// Export a generic GGUF v3 tensor container from tensors held in memory.
///
/// [`GgufWriter`] writes the same file one tensor at a time.
pub fn write_gguf(
    path: &Path,
    tensors: &[TensorData],
    quantization: GgufQuantization,
) -> Result<u64, String> {
    let bytes = encode_gguf(tensors, quantization)?;

    AtomicFile::create(path)
        .and_then(|mut file| {
            file.write_all(&bytes)?;
            file.persist()
        })
        .map_err(|error| format!("Failed to write {}: {error}", path.display()))?;

    Ok(bytes.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_tensor(
        tensor: &TensorData,
        quantization: GgufQuantization,
    ) -> Result<(u32, Vec<u8>), String> {
        let info = TensorInfo::new(
            &tensor.name,
            tensor.dtype.clone(),
            tensor.shape.clone(),
            tensor.raw.len(),
        );
        let layout = plan_tensors(&[info], quantization)?.remove(0);
        let type_id = layout.stored.id().ok_or("no type id")?;
        Ok((type_id, encode_data(&layout, &tensor.raw)?))
    }

    #[test]
    fn gguf_header() {
        let tensor = TensorData::from_f32("weight", vec![2, 32], &[1.0; 64]);

        let bytes = encode_gguf(&[tensor], GgufQuantization::Q4_0).unwrap();

        assert_eq!(&bytes[..4], b"GGUF");
        assert_eq!(&bytes[4..8], &3u32.to_le_bytes());
        assert_eq!(&bytes[8..16], &1u64.to_le_bytes());
        assert_eq!(bytes.len() % ALIGNMENT, 0);
    }

    #[test]
    fn correct_quantization_types() {
        let tensor = TensorData::from_f32("weight", vec![2, 32], &[1.0; 64]);

        let q4 = encode_tensor(&tensor, GgufQuantization::Q4_0).unwrap();
        let q4_1 = encode_tensor(&tensor, GgufQuantization::Q4_1).unwrap();
        let q5 = encode_tensor(&tensor, GgufQuantization::Q5_0).unwrap();
        let q8 = encode_tensor(&tensor, GgufQuantization::Q8_0).unwrap();
        let q8_1 = encode_tensor(&tensor, GgufQuantization::Q8_1).unwrap();

        assert_eq!(q4.0, 2);
        assert_eq!(q4.1.len(), 36);
        assert_eq!(q4_1.0, 3);
        assert_eq!(q4_1.1.len(), 40);
        assert_eq!(q5.0, 6);
        assert_eq!(q5.1.len(), 44);
        assert_eq!(q8.0, 8);
        assert_eq!(q8.1.len(), 68);
        assert_eq!(q8_1.0, 9);
        assert_eq!(q8_1.1.len(), 72);
    }

    #[test]
    fn gguf_header_and_alignment_for_q4_1_and_q8_1() {
        let tensor = TensorData::from_f32("weight", vec![2, 32], &[1.0; 64]);

        for quantization in [GgufQuantization::Q4_1, GgufQuantization::Q8_1] {
            let bytes = encode_gguf(std::slice::from_ref(&tensor), quantization).unwrap();

            assert_eq!(&bytes[..4], b"GGUF");
            assert_eq!(&bytes[4..8], &3u32.to_le_bytes());
            assert_eq!(&bytes[8..16], &1u64.to_le_bytes());
            assert_eq!(bytes.len() % ALIGNMENT, 0);
        }
    }

    #[test]
    fn preserves_unaligned_tensors() {
        let tensor = TensorData::from_f32("bias", vec![3], &[1.0, 2.0, 3.0]);

        for quantization in [
            GgufQuantization::Q4_0,
            GgufQuantization::Q4_1,
            GgufQuantization::Q5_0,
            GgufQuantization::Q8_0,
            GgufQuantization::Q8_1,
        ] {
            let exported = encode_tensor(&tensor, quantization).unwrap();

            assert_eq!(exported, (0, tensor.raw.clone()));
        }
    }

    #[test]
    fn rejects_duplicate_names() {
        let tensor = TensorData::from_f32("weight", vec![2, 32], &[1.0; 64]);

        assert!(encode_gguf(&[tensor.clone(), tensor], GgufQuantization::Q8_0,).is_err());
    }

    #[test]
    fn rejects_invalid_tensor_length() {
        let tensor = TensorData::from_f32("weight", vec![2, 32], &[1.0; 32]);

        assert!(encode_tensor(&tensor, GgufQuantization::Q4_0).is_err());
    }
}
