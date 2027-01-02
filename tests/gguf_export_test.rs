use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crushml::engine::{run_gguf_export, CrushConfig};
use crushml::gguf_reader::{read_gguf, GgufType};

#[test]
fn gguf_selected_types_round_trip_in_requested_order() {
    let dir = temp_output_dir("selected");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args([
            "run",
            "--demo",
            "--format",
            "gguf",
            "--gguf-types",
            "q8_1,q4_1",
            "--json",
            "--output",
        ])
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let artifacts = result["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 2);
    for (item, (name, kind, threshold)) in artifacts.iter().zip([
        ("Q8_1", GgufType::Q8_1, 0.99),
        ("Q4_1", GgufType::Q4_1, 0.9),
    ]) {
        assert_eq!(item["quantization"], name);
        let path = PathBuf::from(item["path"].as_str().unwrap());
        assert!(path.ends_with(format!("model_{}.gguf", name.to_lowercase())));
        let gguf = read_gguf(&path).unwrap();
        let weights = gguf
            .tensors
            .iter()
            .find(|t| t.dtype == kind)
            .expect("selected encoding");
        let decoded = weights.to_f32().unwrap();
        assert!(!decoded.is_empty() && decoded.iter().all(|x| x.is_finite()));
        let cosine = item["cosine_similarity"].as_f64().unwrap();
        let diff = item["max_abs_diff"].as_f64().unwrap();
        assert!(cosine > threshold && cosine <= 1.0);
        assert!(diff.is_finite() && diff > 0.0);
    }
    assert!(
        artifacts[0]["max_abs_diff"].as_f64().unwrap()
            < artifacts[1]["max_abs_diff"].as_f64().unwrap()
    );
}

#[test]
fn invalid_gguf_selectors_do_not_create_artifacts() {
    for types in ["q4_1,unknown", "q4_0,,q8_1", "q4_1,q4_1", ""] {
        let dir = temp_output_dir("invalid");
        let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .args([
                "run",
                "--demo",
                "--format",
                "gguf",
                "--gguf-types",
                types,
                "--output",
            ])
            .arg(&dir)
            .output()
            .unwrap();
        assert!(!output.status.success(), "accepted {types:?}");
        assert!(fs::read_dir(dir).unwrap().next().is_none());
    }
}

fn temp_output_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("crushml-gguf-fidelity-{tag}-{nanos}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn gguf_export_reports_fidelity_metrics_with_q8_better_than_q4() {
    let out_dir = temp_output_dir("engine");
    let cfg = CrushConfig {
        demo: true,
        output_dir: out_dir.clone(),
        seed: 42,
        ..CrushConfig::default()
    };

    let result = run_gguf_export(&cfg).expect("gguf export succeeds");
    assert_eq!(result.artifacts.len(), 2);

    let q4 = result
        .artifacts
        .iter()
        .find(|a| a.quantization == "Q4_0")
        .expect("Q4_0 artifact");
    let q8 = result
        .artifacts
        .iter()
        .find(|a| a.quantization == "Q8_0")
        .expect("Q8_0 artifact");

    assert!(
        q4.cosine_similarity.is_finite() && q4.cosine_similarity > 0.9,
        "unexpected Q4_0 cosine similarity: {}",
        q4.cosine_similarity
    );
    assert!(
        q8.cosine_similarity.is_finite() && q8.cosine_similarity > 0.99,
        "unexpected Q8_0 cosine similarity: {}",
        q8.cosine_similarity
    );
    assert!(
        q8.cosine_similarity > q4.cosine_similarity,
        "expected Q8_0 cosine ({}) > Q4_0 cosine ({})",
        q8.cosine_similarity,
        q4.cosine_similarity
    );
    assert!(
        q8.max_abs_diff < q4.max_abs_diff,
        "expected Q8_0 max_abs_diff ({}) < Q4_0 max_abs_diff ({})",
        q8.max_abs_diff,
        q4.max_abs_diff
    );
    assert!(q8.max_abs_diff >= 0.0 && q4.max_abs_diff > 0.0);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn cli_gguf_export_outputs_fidelity_in_json_and_text() {
    let bin = env!("CARGO_BIN_EXE_crushml");

    let json_dir = temp_output_dir("cli-json");
    let json_out = Command::new(bin)
        .args([
            "run",
            "--demo",
            "--format",
            "gguf",
            "--json",
            "--output",
            json_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run json cli");
    assert!(
        json_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&json_out.stdout).expect("valid json output");
    let artifacts = parsed["artifacts"].as_array().expect("artifacts array");
    assert_eq!(artifacts.len(), 2);
    let q4_cos = artifacts[0]["cosine_similarity"].as_f64().expect("q4 cos");
    let q8_cos = artifacts[1]["cosine_similarity"].as_f64().expect("q8 cos");
    let q4_mad = artifacts[0]["max_abs_diff"].as_f64().expect("q4 mad");
    let q8_mad = artifacts[1]["max_abs_diff"].as_f64().expect("q8 mad");
    assert!(q8_cos > q4_cos);
    assert!(q8_mad < q4_mad);
    let _ = fs::remove_dir_all(&json_dir);

    let text_dir = temp_output_dir("cli-text");
    let text_out = Command::new(bin)
        .args([
            "run",
            "--demo",
            "--format",
            "gguf",
            "--output",
            text_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run text cli");
    assert!(
        text_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(stdout.contains("Q4_0:"));
    assert!(stdout.contains("Q8_0:"));
    assert!(stdout.contains("cosine "));
    assert!(stdout.contains("max_abs_diff "));
    let _ = fs::remove_dir_all(&text_dir);
}

#[test]
fn deserializes_legacy_gguf_export_json_without_fidelity_fields() {
    use crushml::engine::GgufExportResult;

    let legacy_json = r#"{
        "source_model": "demo_mlp_safetensors (64-256-128-8)",
        "tensor_count": 6,
        "output_dir": "/tmp/run-legacy-gguf",
        "artifacts": [
            {
                "quantization": "Q4_0",
                "path": "/tmp/run-legacy-gguf/model_q4_0.gguf",
                "size_bytes": 12345
            }
        ]
    }"#;

    let parsed: GgufExportResult =
        serde_json::from_str(legacy_json).expect("legacy GGUF export JSON deserializes");
    assert_eq!(parsed.artifacts.len(), 1);
    assert_eq!(parsed.artifacts[0].quantization, "Q4_0");
    assert_eq!(parsed.artifacts[0].size_bytes, 12345);
    assert_eq!(parsed.artifacts[0].cosine_similarity, 0.0);
    assert_eq!(parsed.artifacts[0].max_abs_diff, 0.0);
}
