//! Write two small checkpoints and compare them.
//!
//! ```text
//! cargo run --example diff_checkpoints
//! ```

use std::fs;

use crushml::diff::diff_checkpoints;
use crushml::safetensors::{write_safetensors, TensorData};

fn main() -> Result<(), String> {
    // A temporary folder, unique to this run.
    let dir = std::env::temp_dir().join(format!("crushml_diff_{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let baseline = dir.join("baseline.safetensors");
    let candidate = dir.join("candidate.safetensors");

    // The two files differ in one value: 4.0 becomes 4.25.
    let before = TensorData::from_f32("weight", vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let after = TensorData::from_f32("weight", vec![2, 2], &[1.0, 2.0, 3.0, 4.25]);
    write_safetensors(&baseline, &[before], None)?;
    write_safetensors(&candidate, &[after], None)?;

    let rows = diff_checkpoints(&baseline, &candidate);
    fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;

    for row in rows? {
        println!(
            "{}: {}, cosine {:?}, max abs diff {:?}",
            row.name, row.status, row.cosine_similarity, row.max_abs_diff
        );
        assert_eq!(row.max_abs_diff, Some(0.25));
    }
    Ok(())
}
