//! Unpack `crushml`-quantized `.safetensors` checkpoints back to standard `F32`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde::Serialize;

use crate::engine::INT4_SHAPES_METADATA_KEY;
use crate::quantize::{
    dequantize_fp16_bytes, dequantize_int4_packed, dequantize_int8, Int4PackedTensor, Int8Tensor,
};
use crate::safetensors::{read_safetensors_with_metadata, write_safetensors, DType, TensorData};

/// Default INT4 quantization block size used by `crushml run`.
pub const DEFAULT_INT4_BLOCK_SIZE: usize = 32;

/// Summary returned by [`dequantize_safetensors`].
#[derive(Debug, Clone, Serialize)]
pub struct DequantSummary {
    pub input_path: String,
    pub output_path: String,
    pub block_size: usize,
    pub input_tensors: usize,
    pub output_tensors: usize,
    pub dequantized_fp16: usize,
    pub dequantized_int8: usize,
    pub dequantized_int4: usize,
    pub passthrough: usize,
    pub bytes_written: u64,
}

fn checked_element_count(name: &str, shape: &[usize]) -> Result<usize, String> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| format!("Tensor '{name}' has overflowing shape {shape:?}"))
    })
}

fn decode_scales(scale_tensor: &TensorData) -> Result<Vec<f32>, String> {
    if scale_tensor.dtype != DType::F32 {
        return Err(format!(
            "Scale tensor '{}' must have dtype F32, got {}",
            scale_tensor.name,
            scale_tensor.dtype.as_str()
        ));
    }
    if scale_tensor.raw.len() % 4 != 0 {
        return Err(format!(
            "Scale tensor '{}' has invalid byte length {}",
            scale_tensor.name,
            scale_tensor.raw.len()
        ));
    }
    Ok(scale_tensor
        .raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn parse_int4_shapes(
    metadata: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, Vec<usize>>, String> {
    let Some(raw) = metadata.get(INT4_SHAPES_METADATA_KEY) else {
        return Ok(BTreeMap::new());
    };
    serde_json::from_str(raw)
        .map_err(|e| format!("Invalid '{INT4_SHAPES_METADATA_KEY}' metadata JSON: {e}"))
}

/// Dequantize a `.safetensors` checkpoint back to standard `F32` tensors.
///
/// Reconstructs:
/// - `F16` tensors via [`dequantize_fp16_bytes`]
/// - `I8` tensors paired with `<name>.scale` (per-tensor or per-channel) via [`dequantize_int8`]
/// - packed `U8` INT4 tensors paired with `<name>.scale` via [`dequantize_int4_packed`],
///   restoring original shapes and trimming padding when `crushml_int4_shapes` metadata is present
///   (falling back to flattened 1D `[raw.len() * 2]` for legacy files without metadata)
///
/// All other tensors (e.g., `F32`, `I64`, `BOOL`, unscaled `I8`/`U8`, or orphan `*.scale`)
/// and file-level `__metadata__` entries are preserved verbatim.
pub fn dequantize_safetensors(
    input: &Path,
    output: &Path,
    block_size: usize,
) -> Result<DequantSummary, String> {
    dequantize_safetensors_with_options(input, output, block_size, false)
}

/// Dequantize as in [`dequantize_safetensors`], optionally omitting `crushml_*`
/// keys from the output metadata. Input metadata is still used to reconstruct INT4 shapes.
pub fn dequantize_safetensors_with_options(
    input: &Path,
    output: &Path,
    block_size: usize,
    strip_metadata: bool,
) -> Result<DequantSummary, String> {
    if block_size < 8 {
        return Err(format!(
            "--block-size must be at least 8 (got {block_size})"
        ));
    }

    let file = read_safetensors_with_metadata(input)?;
    let input_tensors = file.tensors.len();
    let int4_shapes = parse_int4_shapes(&file.metadata)?;

    let mut scale_by_name: HashMap<&str, &TensorData> = HashMap::new();
    for tensor in &file.tensors {
        if tensor.name.ends_with(".scale") {
            scale_by_name.insert(tensor.name.as_str(), tensor);
        }
    }

    let mut consumed_scales: HashSet<String> = HashSet::new();
    let mut out_tensors: Vec<TensorData> = Vec::with_capacity(file.tensors.len());
    let mut dequantized_fp16 = 0usize;
    let mut dequantized_int8 = 0usize;
    let mut dequantized_int4 = 0usize;
    let mut passthrough = 0usize;

    for tensor in &file.tensors {
        if tensor.name.ends_with(".scale") && consumed_scales.contains(&tensor.name) {
            continue;
        }

        let scale_key = format!("{}.scale", tensor.name);
        match tensor.dtype {
            DType::F16 => {
                if tensor.raw.len() % 2 != 0 {
                    return Err(format!(
                        "F16 tensor '{}' has odd byte length {}",
                        tensor.name,
                        tensor.raw.len()
                    ));
                }
                let expected = checked_element_count(&tensor.name, &tensor.shape)?;
                if tensor.raw.len() != expected * 2 {
                    return Err(format!(
                        "F16 tensor '{}' byte length {} does not match shape {:?} ({} bytes expected)",
                        tensor.name,
                        tensor.raw.len(),
                        tensor.shape,
                        expected * 2
                    ));
                }
                let vals = dequantize_fp16_bytes(&tensor.raw);
                out_tensors.push(TensorData::from_f32(
                    &tensor.name,
                    tensor.shape.clone(),
                    &vals,
                ));
                dequantized_fp16 += 1;
            }
            DType::I8 => {
                if let Some(scale_tensor) = scale_by_name.get(scale_key.as_str()) {
                    let scales = decode_scales(scale_tensor)?;
                    let expected = checked_element_count(&tensor.name, &tensor.shape)?;
                    if tensor.raw.len() != expected {
                        return Err(format!(
                            "I8 tensor '{}' byte length {} does not match shape {:?}",
                            tensor.name,
                            tensor.raw.len(),
                            tensor.shape
                        ));
                    }
                    let per_channel = if scales.len() == 1 {
                        false
                    } else if tensor.shape.len() >= 2
                        && tensor.shape[0] > 0
                        && scales.len() == tensor.shape[0]
                    {
                        true
                    } else {
                        return Err(format!(
                            "I8 tensor '{}' has {} scale(s), expected 1 or shape[0]={:?}",
                            tensor.name,
                            scales.len(),
                            tensor.shape.first()
                        ));
                    };
                    let data: Vec<i8> = tensor.raw.iter().map(|&b| b as i8).collect();
                    let q = Int8Tensor {
                        data,
                        scales,
                        per_channel,
                    };
                    let vals = dequantize_int8(&q, &tensor.shape);
                    out_tensors.push(TensorData::from_f32(
                        &tensor.name,
                        tensor.shape.clone(),
                        &vals,
                    ));
                    consumed_scales.insert(scale_key);
                    dequantized_int8 += 1;
                } else {
                    out_tensors.push(tensor.clone());
                    passthrough += 1;
                }
            }
            DType::U8 => {
                if let Some(scale_tensor) = scale_by_name.get(scale_key.as_str()) {
                    let scales = decode_scales(scale_tensor)?;
                    let (elem_len, out_shape) = if let Some(orig_shape) =
                        int4_shapes.get(&tensor.name)
                    {
                        let orig_len = checked_element_count(&tensor.name, orig_shape)?;
                        if orig_len.div_ceil(2) != tensor.raw.len() {
                            return Err(format!(
                                    "Packed INT4 tensor '{}' metadata shape {:?} ({} element(s)) does not match packed byte length {}",
                                    tensor.name,
                                    orig_shape,
                                    orig_len,
                                    tensor.raw.len()
                                ));
                        }
                        (orig_len, orig_shape.clone())
                    } else {
                        let padded_len = tensor.raw.len().checked_mul(2).ok_or_else(|| {
                            format!("Packed INT4 tensor '{}' is too large", tensor.name)
                        })?;
                        (padded_len, vec![padded_len])
                    };
                    let expected_scales = if elem_len == 0 {
                        0
                    } else {
                        elem_len.div_ceil(block_size)
                    };
                    if scales.len() != expected_scales {
                        return Err(format!(
                            "Packed INT4 tensor '{}' has {} scale(s), expected {} for {} element(s) with block_size={}",
                            tensor.name,
                            scales.len(),
                            expected_scales,
                            elem_len,
                            block_size
                        ));
                    }
                    let q = Int4PackedTensor {
                        packed: tensor.raw.clone(),
                        scales,
                        len: elem_len,
                    };
                    let vals = dequantize_int4_packed(&q, block_size);
                    out_tensors.push(TensorData::from_f32(&tensor.name, out_shape, &vals));
                    consumed_scales.insert(scale_key);
                    dequantized_int4 += 1;
                } else {
                    out_tensors.push(tensor.clone());
                    passthrough += 1;
                }
            }
            _ => {
                // Skip consumed scale tensors even if they appeared before their base tensor.
                if tensor.name.ends_with(".scale") {
                    let base_name = &tensor.name[..tensor.name.len() - ".scale".len()];
                    let will_be_consumed = file
                        .tensors
                        .iter()
                        .any(|t| t.name == base_name && matches!(t.dtype, DType::I8 | DType::U8));
                    if will_be_consumed {
                        continue;
                    }
                }
                out_tensors.push(tensor.clone());
                passthrough += 1;
            }
        }
    }

    let mut metadata = file.metadata;
    if strip_metadata {
        metadata.retain(|key, _| !key.starts_with("crushml_"));
    }
    let metadata = (!metadata.is_empty()).then_some(metadata);
    let output_tensors = out_tensors.len();
    let bytes_written = write_safetensors(output, &out_tensors, metadata)?;

    Ok(DequantSummary {
        input_path: input.display().to_string(),
        output_path: output.display().to_string(),
        block_size,
        input_tensors,
        output_tensors,
        dequantized_fp16,
        dequantized_int8,
        dequantized_int4,
        passthrough,
        bytes_written,
    })
}
