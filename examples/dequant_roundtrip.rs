//! Quantize a checkpoint, unpack its INT4 variant back to F32, and check it.
//!
//! ```text
//! cargo run --example dequant_roundtrip
//! ```

use std::fs;
use std::path::Path;

use crushml::dequant::{dequantize_safetensors, DEFAULT_INT4_BLOCK_SIZE};
use crushml::safetensors::{read_safetensors, write_safetensors, DType, TensorData};
use crushml::{run_crush, CrushConfig};

fn main() -> Result<(), String> {
    // A temporary folder, unique to this run.
    let dir = std::env::temp_dir().join(format!("crushml_dequant_{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let result = roundtrip(&dir);
    fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
    result
}

fn roundtrip(dir: &Path) -> Result<(), String> {
    // 5 x 7 = 35 values: an odd count, so the last packed byte is only half used.
    let weights: Vec<f32> = (0..35).map(|i| (i as f32 - 17.0) / 17.0).collect();
    let tensor = TensorData::from_f32("weight", vec![5, 7], &weights);
    let input = dir.join("model.safetensors");
    write_safetensors(&input, &[tensor], None)?;

    let crushed = run_crush(&CrushConfig {
        model_path: Some(input),
        output_dir: dir.join("out"),
        ..Default::default()
    })?;
    let int4 = crushed
        .variants
        .iter()
        .find(|v| v.variant == "int4_packed")
        .ok_or("int4_packed variant is missing")?;

    let output = dir.join("restored.safetensors");
    dequantize_safetensors(Path::new(&int4.artifact), &output, DEFAULT_INT4_BLOCK_SIZE)?;

    let restored = read_safetensors(&output)?;
    let weight = restored
        .iter()
        .find(|t| t.name == "weight")
        .ok_or("tensor 'weight' is missing")?;
    assert_eq!(weight.dtype, DType::F32);
    assert_eq!(weight.shape, vec![5, 7]);

    let values = weight.to_f32()?;
    assert_eq!(values.len(), weights.len());

    // Cosine similarity: 1.0 means both lists point in the same direction.
    let dot: f32 = weights.iter().zip(&values).map(|(a, b)| a * b).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let cosine = dot / (norm(&weights) * norm(&values));
    assert!(cosine > 0.98, "cosine similarity {cosine} is too low");

    println!("weight: {:?} restored, cosine {cosine:.6}", weight.shape);
    Ok(())
}
