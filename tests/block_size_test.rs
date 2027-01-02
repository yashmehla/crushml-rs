use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crushml::dequant::dequantize_safetensors;
use crushml::engine::{run_crush, CrushConfig};

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "crushml_block_size_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn run_supports_block_size_16_and_64_and_records_metadata() {
    for block_size in [16usize, 64usize] {
        let dir = temp_dir(&format!("bs{block_size}"));
        let res = run_crush(&CrushConfig {
            output_dir: dir.clone(),
            int4_block_size: block_size,
            demo: true,
            ..Default::default()
        })
        .unwrap();

        assert_eq!(res.int4_block_size, Some(block_size));
        let results_json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&res.results_path).unwrap()).unwrap();
        assert_eq!(results_json["int4_block_size"], block_size);

        // Verify the emitted INT4 artifact matches the chosen block size via dequant.
        let int4_path = PathBuf::from(&res.output_dir).join("model_int4_packed.safetensors");
        let restored_path = dir.join("restored.safetensors");
        let summary = dequantize_safetensors(&int4_path, &restored_path, block_size).unwrap();
        assert!(summary.dequantized_int4 > 0);

        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn cli_rejects_invalid_block_size_and_accepts_power_of_two() {
    for bad in ["0", "4", "24", "48"] {
        let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .args(["run", "--demo", "--block-size", bad])
            .output()
            .expect("failed to execute crushml run");
        assert!(
            !output.status.success(),
            "expected failure for --block-size {bad}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--block-size"),
            "unexpected stderr for {bad}: {stderr}"
        );
    }

    let dir = temp_dir("cli16");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args([
            "run",
            "--demo",
            "--block-size",
            "16",
            "--output",
            dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("failed to execute crushml run");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["int4_block_size"], 16);

    let _ = fs::remove_dir_all(&dir);
}
