use crushml::gguf::{write_gguf, GgufQuantization};
use crushml::safetensors::TensorData;
use std::{fs, path::PathBuf};

fn main() -> Result<(), String> {
    let directory = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .expect("Output directory required"),
    );

    let mut state = 42_u32;
    let mut weights = Vec::new();

    for block in 0..256 {
        let scale = match block % 4 {
            0 => 0.001,
            1 => 0.1,
            2 => 1.0,
            _ => 1000.0,
        };

        for _ in 0..32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;

            let value = (state >> 8) as f32 / 16777216.0;
            weights.push((value * 2.0 - 1.0) * scale);
        }
    }

    let tensor = TensorData::from_f32("stress.weight", vec![256, 32], &weights);

    fs::write(directory.join("stress.raw"), &tensor.raw).map_err(|error| error.to_string())?;

    write_gguf(
        &directory.join("stress_q4.gguf"),
        std::slice::from_ref(&tensor),
        GgufQuantization::Q4_0,
    )?;

    write_gguf(
        &directory.join("stress_q8.gguf"),
        &[tensor],
        GgufQuantization::Q8_0,
    )?;

    println!("Generated 8192 weights across 256 blocks");

    Ok(())
}
