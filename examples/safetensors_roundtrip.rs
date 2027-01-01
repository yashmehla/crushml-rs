//! Write tensors to a `.safetensors` file, read them back, and check that they match.
//!
//! ```text
//! cargo run --example safetensors_roundtrip
//! ```
//!
//! The file is created in the system temporary directory and removed afterwards.

use std::fs;

use crushml::safetensors::{read_safetensors, write_safetensors, DType, TensorData};

fn main() -> Result<(), String> {
    // Listed in name order, which is the order `read_safetensors` returns.
    let tensors = [
        TensorData {
            name: "position_ids".into(),
            dtype: DType::I64,
            shape: vec![3],
            raw: [0_i64, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
        TensorData::from_f32("weight", vec![2, 3], &[-1.0, -0.5, 0.0, 0.25, 0.5, 1.0]),
    ];

    let path = std::env::temp_dir().join(format!(
        "crushml_roundtrip_{}.safetensors",
        std::process::id()
    ));
    let size = write_safetensors(&path, &tensors, None)?;
    let loaded = read_safetensors(&path);
    fs::remove_file(&path).map_err(|e| format!("Failed to remove {}: {e}", path.display()))?;
    let loaded = loaded?;

    assert_eq!(loaded.len(), tensors.len(), "tensor count");
    for (before, after) in tensors.iter().zip(&loaded) {
        assert_eq!(before.name, after.name);
        assert_eq!(before.dtype, after.dtype);
        assert_eq!(before.shape, after.shape);
        assert_eq!(before.raw, after.raw);
        println!(
            "{}: {} {:?}, {} bytes match",
            after.name,
            after.dtype.as_str(),
            after.shape,
            after.raw.len()
        );
    }
    println!("Round trip OK ({size} bytes on disk)");
    Ok(())
}
