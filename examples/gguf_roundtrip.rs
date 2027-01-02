//! Export a tensor to GGUF, read it back, and check the values.
//!
//! ```text
//! cargo run --example gguf_roundtrip
//! ```

use std::fs;

use crushml::gguf::{write_gguf, GgufQuantization};
use crushml::gguf_reader::read_gguf;
use crushml::safetensors::TensorData;

fn main() -> Result<(), String> {
    // A temporary folder, unique to this run.
    let dir = std::env::temp_dir().join(format!("crushml_gguf_{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join("model.gguf");

    // Quantization works on blocks of 32 values, so each row has 32.
    let weights: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 32.0).collect();
    let tensor = TensorData::from_f32("weight", vec![2, 32], &weights);
    write_gguf(&path, &[tensor], GgufQuantization::Q8_0)?;

    let file = read_gguf(&path);
    fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
    let file = file?;

    let loaded = file.tensor("weight").ok_or("tensor 'weight' is missing")?;
    assert_eq!(loaded.shape, vec![2, 32]);

    let values = loaded.to_f32()?;
    assert_eq!(values.len(), weights.len());

    // Quantization is lossy, so compare with a tolerance.
    let max_error = weights
        .iter()
        .zip(&values)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_error <= 0.01, "error {max_error} is too high");

    println!(
        "GGUF v{}: weight {:?}, max error {max_error:.4}",
        file.version, loaded.shape
    );
    Ok(())
}
