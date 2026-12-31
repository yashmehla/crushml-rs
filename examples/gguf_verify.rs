use crushml::gguf::{write_gguf, GgufQuantization};
use crushml::safetensors::{DType, TensorData};
use std::path::PathBuf;

fn main() -> Result<(), String> {
    let directory = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .expect("Output directory required"),
    );

    let weights: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 8.0).collect();

    let tensors = vec![
        TensorData::from_f32("weight", vec![2, 32], &weights),
        TensorData::from_f32("bias", vec![3], &[1.0, -2.0, 3.0]),
        TensorData {
            name: "position_ids".into(),
            dtype: DType::I64,
            shape: vec![3],
            raw: [0_i64, -1, 9007199254740993]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        },
    ];

    for (filename, quantization) in [
        ("test_q4.gguf", GgufQuantization::Q4_0),
        ("test_q8.gguf", GgufQuantization::Q8_0),
    ] {
        let bytes = write_gguf(&directory.join(filename), &tensors, quantization)?;

        println!("{filename}: {bytes} bytes");
    }

    Ok(())
}
