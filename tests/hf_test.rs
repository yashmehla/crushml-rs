use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crushml::hf::{is_hf_uri, resolve_model_path};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn local_paths_pass_through_unchanged() {
    let local = Path::new("./some/local/model.safetensors");
    assert!(!is_hf_uri(local));
    assert_eq!(resolve_model_path(local).unwrap(), local);
}

#[cfg(unix)]
#[test]
fn non_unicode_local_path_is_not_classified_as_hf_uri() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let raw = Path::new(OsStr::from_bytes(b"hf://org/\xffmodel.safetensors"));
    assert!(!is_hf_uri(raw));
    assert_eq!(resolve_model_path(raw).unwrap(), raw);
}

#[cfg(not(feature = "hf"))]
#[test]
fn cli_hf_uri_fails_with_actionable_hint_when_feature_disabled() {
    for (args, expected_code) in [
        (vec!["run", "hf://org/repo"], 1),
        (vec!["run", "hf://org/repo", "--json"], 1),
        (vec!["run", "HF://org/repo"], 1),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .args(&args)
            .output()
            .expect("run crushml CLI");
        assert_eq!(
            output.status.code(),
            Some(expected_code),
            "unexpected exit code for {args:?}"
        );
        assert!(
            output.stdout.is_empty(),
            "stdout must stay empty on error for {args:?}, got: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--features hf"),
            "stderr missing feature hint for {args:?}: {stderr}"
        );
    }
}

#[test]
fn cli_invalid_flags_fail_before_hf_resolution() {
    let dir = TempDir::new("crushml_hf_invalid_flags");
    let cache_root = dir.path().join("cache");
    fs::create_dir_all(&cache_root).unwrap();

    for args in [
        vec!["run", "hf://org/repo", "--threads", "0"],
        vec!["run", "hf://org/repo", "--format", "gguf", "--mmap"],
        vec!["run", "hf://org/repo", "--format", "gguf", "--ui"],
        vec!["run", "hf://org/repo", "--max-drop", "2.0"],
    ] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_crushml"));
        cmd.args(&args);
        #[cfg(windows)]
        cmd.env("LOCALAPPDATA", &cache_root);
        #[cfg(target_os = "macos")]
        cmd.env("HOME", &cache_root);
        #[cfg(all(unix, not(target_os = "macos")))]
        cmd.env("XDG_CACHE_HOME", &cache_root);

        let output = cmd.output().expect("run crushml CLI");
        assert_eq!(
            output.status.code(),
            Some(2),
            "expected CLI validation exit code 2 for {args:?}, stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stdout.is_empty(),
            "stdout must stay empty on CLI error for {args:?}"
        );
    }
    assert_eq!(
        fs::read_dir(&cache_root).unwrap().count(),
        0,
        "invalid CLI invocations must not touch the cache directory"
    );
}

#[test]
fn cli_demo_ignores_hf_uri_without_downloading() {
    let dir = TempDir::new("crushml_hf_demo");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "hf://org/repo", "--demo", "--json", "--output"])
        .arg(dir.path())
        .output()
        .expect("run crushml CLI");
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("stdout must be clean JSON");
    assert_eq!(parsed["variants"].as_array().unwrap().len(), 5);
}

#[cfg(feature = "hf")]
#[test]
fn cli_hf_cache_hit_runs_end_to_end_without_network() {
    use crushml::safetensors::{write_safetensors, TensorData};

    let dir = TempDir::new("crushml_hf_cli_cache_hit");
    let cache_root = dir.path().join("cache");
    let out_dir = dir.path().join("out");
    fs::create_dir_all(&cache_root).unwrap();

    // Hex-encoded org ("acme") and repo ("tiny") matching the cache layout.
    let model_dir = cache_root
        .join("crushml")
        .join("hf")
        .join("61636d65")
        .join("74696e79");
    fs::create_dir_all(&model_dir).unwrap();
    let model_path = model_dir.join("model.safetensors");
    let weights = TensorData::from_f32("w", vec![4, 8], &[0.25; 32]);
    write_safetensors(&model_path, &[weights], None).unwrap();

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_crushml"));
    cmd.args(["run", "hf://acme/tiny", "--json", "--output"])
        .arg(&out_dir);
    #[cfg(windows)]
    cmd.env("LOCALAPPDATA", &cache_root);
    #[cfg(target_os = "macos")]
    {
        let mac_cache = cache_root.join("Library").join("Caches");
        let mac_model_dir = mac_cache
            .join("crushml")
            .join("hf")
            .join("61636d65")
            .join("74696e79");
        fs::create_dir_all(&mac_model_dir).unwrap();
        fs::copy(&model_path, mac_model_dir.join("model.safetensors")).unwrap();
        cmd.env("HOME", &cache_root);
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    cmd.env("XDG_CACHE_HOME", &cache_root);

    let output = cmd.output().expect("run crushml CLI");
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("stdout must be clean JSON");
    assert_eq!(parsed["tensor_count"].as_u64(), Some(1));
    assert_eq!(parsed["variants"].as_array().unwrap().len(), 5);

    // Cached model with --mmap and --json.
    let out_mmap = dir.path().join("out_mmap");
    let mut cmd_mmap = Command::new(env!("CARGO_BIN_EXE_crushml"));
    cmd_mmap
        .args(["run", "hf://acme/tiny", "--mmap", "--json", "--output"])
        .arg(&out_mmap);
    #[cfg(windows)]
    cmd_mmap.env("LOCALAPPDATA", &cache_root);
    #[cfg(target_os = "macos")]
    cmd_mmap.env("HOME", &cache_root);
    #[cfg(all(unix, not(target_os = "macos")))]
    cmd_mmap.env("XDG_CACHE_HOME", &cache_root);
    let output_mmap = cmd_mmap.output().expect("run crushml --mmap CLI");
    assert_eq!(
        output_mmap.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output_mmap.stderr)
    );
    let parsed_mmap: serde_json::Value =
        serde_json::from_slice(&output_mmap.stdout).expect("stdout must be clean JSON");
    assert_eq!(parsed_mmap["tensor_count"].as_u64(), Some(1));

    // Cached model with --format gguf and --json.
    let out_gguf = dir.path().join("out_gguf");
    let mut cmd_gguf = Command::new(env!("CARGO_BIN_EXE_crushml"));
    cmd_gguf
        .args([
            "run",
            "hf://acme/tiny",
            "--format",
            "gguf",
            "--json",
            "--output",
        ])
        .arg(&out_gguf);
    #[cfg(windows)]
    cmd_gguf.env("LOCALAPPDATA", &cache_root);
    #[cfg(target_os = "macos")]
    cmd_gguf.env("HOME", &cache_root);
    #[cfg(all(unix, not(target_os = "macos")))]
    cmd_gguf.env("XDG_CACHE_HOME", &cache_root);
    let output_gguf = cmd_gguf.output().expect("run crushml --format gguf CLI");
    assert_eq!(
        output_gguf.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output_gguf.stderr)
    );
    let parsed_gguf: serde_json::Value =
        serde_json::from_slice(&output_gguf.stdout).expect("stdout must be clean JSON");
    assert_eq!(parsed_gguf["tensor_count"].as_u64(), Some(1));
    assert_eq!(parsed_gguf["artifacts"].as_array().unwrap().len(), 2);
}

#[cfg(feature = "hf")]
#[test]
fn cli_hf_invalid_uri_exits_one_with_clean_stdout() {
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "hf://org/../escape", "--json"])
        .output()
        .expect("run crushml CLI");
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Invalid Hugging Face URI"));
}
