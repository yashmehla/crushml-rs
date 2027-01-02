use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::gguf_quant::{
    quantize_q4_0, quantize_q4_1, quantize_q5_0, quantize_q8_0, quantize_q8_1,
};
use crate::safetensors::{DType, TensorData};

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

struct EncodedTensor {
    name: String,
    shape: Vec<usize>,
    type_id: u32,
    data: Vec<u8>,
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

fn encode_tensor(
    tensor: &TensorData,
    quantization: GgufQuantization,
) -> Result<EncodedTensor, String> {
    if tensor.name.is_empty() || tensor.name.contains('\0') || tensor.name.len() > 63 {
        return Err(format!("Invalid GGUF tensor name: {}", tensor.name));
    }

    if tensor.shape.is_empty() || tensor.shape.len() > 4 || tensor.shape.contains(&0) {
        return Err(format!("Unsupported tensor shape: {}", tensor.name));
    }

    let elements = tensor
        .shape
        .iter()
        .try_fold(1usize, |count, &dimension| count.checked_mul(dimension))
        .ok_or_else(|| format!("Tensor size overflow: {}", tensor.name))?;

    let (original_type, element_size) = match tensor.dtype {
        DType::F32 => (0, 4),
        DType::F16 => (1, 2),
        DType::BF16 => (30, 2),
        DType::F64 => (28, 8),
        DType::I8 => (24, 1),
        DType::I16 => (25, 2),
        DType::I32 => (26, 4),
        DType::I64 => (27, 8),
        _ => {
            return Err(format!(
                "Unsupported GGUF data type for tensor '{}': {:?}",
                tensor.name, tensor.dtype
            ));
        }
    };

    if elements.checked_mul(element_size) != Some(tensor.raw.len()) {
        return Err(format!("Invalid tensor byte length: {}", tensor.name));
    }

    let row_size = tensor.shape[tensor.shape.len() - 1];

    let eligible = tensor.dtype.is_float() && tensor.shape.len() >= 2 && row_size % 32 == 0;

    let (type_id, data) = if eligible {
        let weights = tensor.to_f32()?;

        match quantization {
            GgufQuantization::Q4_0 => (2, quantize_q4_0(&weights)?),
            GgufQuantization::Q4_1 => (3, quantize_q4_1(&weights)?),
            GgufQuantization::Q5_0 => (6, quantize_q5_0(&weights)?),
            GgufQuantization::Q8_0 => (8, quantize_q8_0(&weights)?),
            GgufQuantization::Q8_1 => (9, quantize_q8_1(&weights)?),
        }
    } else {
        (original_type, tensor.raw.clone())
    };

    Ok(EncodedTensor {
        name: tensor.name.clone(),
        shape: tensor.shape.clone(),
        type_id,
        data,
    })
}

fn encode_gguf(tensors: &[TensorData], quantization: GgufQuantization) -> Result<Vec<u8>, String> {
    if tensors.is_empty() {
        return Err("Cannot export an empty tensor list".into());
    }

    let mut names = BTreeSet::new();
    let mut encoded = Vec::with_capacity(tensors.len());

    for tensor in tensors {
        if !names.insert(tensor.name.as_str()) {
            return Err(format!("Duplicate tensor name: {}", tensor.name));
        }

        encoded.push(encode_tensor(tensor, quantization)?);
    }

    let mut output = Vec::new();

    output.extend_from_slice(b"GGUF");
    write_u32(&mut output, 3);
    write_u64(&mut output, encoded.len() as u64);
    write_u64(&mut output, 2);

    write_metadata_u32(&mut output, "general.alignment", 32);
    write_metadata_u32(&mut output, "general.quantization_version", 2);

    let mut offset = 0usize;

    for tensor in &encoded {
        write_string(&mut output, &tensor.name);
        write_u32(&mut output, tensor.shape.len() as u32);

        // GGML stores the fastest-changing dimension first.
        for &dimension in tensor.shape.iter().rev() {
            write_u64(&mut output, dimension as u64);
        }

        write_u32(&mut output, tensor.type_id);
        write_u64(&mut output, offset as u64);

        offset = align(
            offset
                .checked_add(tensor.data.len())
                .ok_or_else(|| "GGUF offset overflow".to_string())?,
        )?;
    }

    output.resize(align(output.len())?, 0);

    for tensor in encoded {
        output.extend_from_slice(&tensor.data);
        output.resize(align(output.len())?, 0);
    }

    Ok(output)
}

/// Export a generic GGUF v3 tensor container.
pub fn write_gguf(
    path: &Path,
    tensors: &[TensorData],
    quantization: GgufQuantization,
) -> Result<u64, String> {
    let bytes = encode_gguf(tensors, quantization)?;

    fs::write(path, &bytes)
        .map_err(|error| format!("Failed to write {}: {error}", path.display()))?;

    Ok(bytes.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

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

        assert_eq!(q4.type_id, 2);
        assert_eq!(q4.data.len(), 36);
        assert_eq!(q4_1.type_id, 3);
        assert_eq!(q4_1.data.len(), 40);
        assert_eq!(q5.type_id, 6);
        assert_eq!(q5.data.len(), 44);
        assert_eq!(q8.type_id, 8);
        assert_eq!(q8.data.len(), 68);
        assert_eq!(q8_1.type_id, 9);
        assert_eq!(q8_1.data.len(), 72);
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

            assert_eq!(exported.type_id, 0);
            assert_eq!(exported.data, tensor.raw);
            assert_eq!(exported.shape, tensor.shape);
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
