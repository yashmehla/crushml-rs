//! Runs the CLI with a file size limit, so that writing really fails halfway.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use crushml::safetensors::{write_safetensors, TensorData};

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "crushml_atomic_cli_{label}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Every file below `dir`, including hidden ones.
fn files(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(files(&path));
        } else {
            found.push(path);
        }
    }
    found
}

/// Run crushml with files limited to 8 blocks (4 or 8 KiB, depending on the shell).
/// With the signal ignored, a write over the limit fails like on a full disk.
fn run_limited(args: &[&str]) -> Output {
    Command::new("sh")
        .args(["-c", "trap '' XFSZ; ulimit -f 8; exec \"$0\" \"$@\""])
        .arg(env!("CARGO_BIN_EXE_crushml"))
        .args(args)
        .output()
        .unwrap()
}

fn assert_failed_write(output: &Output) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(stderr.contains("Failed to write"), "{stderr}");
}

/// 64 KiB of weights, in tensors small enough that the first ones are written.
fn write_model(path: &Path) {
    let values: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.37).sin()).collect();
    let tensors: Vec<TensorData> = (0..16)
        .map(|i| TensorData::from_f32(format!("layer{i}.weight"), vec![32, 32], &values))
        .collect();
    write_safetensors(path, &tensors, None).unwrap();
}

#[test]
fn a_failed_run_leaves_no_files() {
    let dir = TempDir::new("run");
    let out = dir.0.join("out");
    for extra in [&[][..], &["--format", "gguf"][..]] {
        let mut args = vec!["run", "--demo", "-o", out.to_str().unwrap()];
        args.extend(extra);
        assert_failed_write(&run_limited(&args));
        assert_eq!(files(&dir.0), Vec::<PathBuf>::new());
    }
}

#[test]
fn a_failed_quantize_leaves_only_the_input() {
    let dir = TempDir::new("quantize");
    let input = dir.0.join("model.safetensors");
    write_model(&input);
    let output = dir.0.join("out.safetensors");
    let args = [
        "quantize",
        input.to_str().unwrap(),
        "--precision",
        "fp16",
        "-o",
        output.to_str().unwrap(),
    ];
    assert_failed_write(&run_limited(&args));
    assert_eq!(files(&dir.0), [input]);
}
