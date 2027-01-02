use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crushml::engine::{run_gguf_export, run_gguf_export_with_types, CrushConfig};
use crushml::gguf::{write_gguf, GgufQuantization, GgufWriter};
use crushml::gguf_reader::{read_gguf, GgufType};
use crushml::safetensors::{write_safetensors, DType, TensorData, TensorInfo};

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

const ALL_TYPES: [GgufQuantization; 5] = [
    GgufQuantization::Q4_0,
    GgufQuantization::Q4_1,
    GgufQuantization::Q5_0,
    GgufQuantization::Q8_0,
    GgufQuantization::Q8_1,
];

/// Tensors in name order that cover every way the exporter stores data.
fn mixed_tensors() -> Vec<TensorData> {
    let values: Vec<f32> = (0..192)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 23.0)
        .collect();
    let tensor = |name: &str, dtype, shape: &[usize], raw: Vec<u8>| TensorData {
        name: name.into(),
        dtype,
        shape: shape.to_vec(),
        raw,
    };
    vec![
        // Quantized, and the encoded size needs padding.
        TensorData::from_f32("a.aligned", vec![3, 64], &values),
        // Stored as they are: rank 1, and a row that is not a multiple of 32.
        TensorData::from_f32("b.bias", vec![5], &values[..5]),
        TensorData::from_f32("c.unaligned", vec![4, 33], &values[..132]),
        tensor(
            "d.f16",
            DType::F16,
            &[2, 32],
            values[..64]
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect(),
        ),
        tensor(
            "e.f64",
            DType::F64,
            &[2, 2, 32],
            values[..128]
                .iter()
                .flat_map(|&v| f64::from(v).to_le_bytes())
                .collect(),
        ),
        // Not floats, so never quantized, even with an aligned row.
        tensor(
            "f.position_ids",
            DType::I64,
            &[1, 32],
            (0..32i64).flat_map(i64::to_le_bytes).collect(),
        ),
        tensor("g.mask", DType::I8, &[7], vec![1, 0, 1, 1, 0, 1, 255]),
    ]
}

fn export(model: PathBuf, out: &std::path::Path) -> Vec<crushml::engine::GgufArtifact> {
    let config = CrushConfig {
        model_path: Some(model),
        output_dir: out.to_path_buf(),
        ..CrushConfig::default()
    };
    run_gguf_export_with_types(&config, &ALL_TYPES)
        .expect("export succeeds")
        .artifacts
}

/// Cosine similarity and largest difference over all float tensors of a written file.
fn reference_fidelity(path: &str, tensors: &[TensorData]) -> (f64, f64) {
    let file = read_gguf(path.as_ref()).unwrap();
    let (mut dot, mut base_norm, mut stored_norm, mut max_diff) = (0.0, 0.0, 0.0, 0.0f64);
    for tensor in tensors.iter().filter(|t| t.dtype.is_float()) {
        let stored = file.tensor(&tensor.name).unwrap().to_f32().unwrap();
        let base = tensor.to_f32().unwrap();
        assert_eq!(base.len(), stored.len());
        for (&x, &y) in base.iter().zip(&stored) {
            let (x, y) = (f64::from(x), f64::from(y));
            dot += x * y;
            base_norm += x * x;
            stored_norm += y * y;
            max_diff = max_diff.max((x - y).abs());
        }
    }
    (dot / (base_norm.sqrt() * stored_norm.sqrt()), max_diff)
}

#[test]
fn streamed_export_matches_write_gguf_for_single_file_and_shards() {
    let dir = temp_output_dir("parity");
    let tensors = mixed_tensors();

    let single = dir.join("single.safetensors");
    write_safetensors(&single, &tensors, None).unwrap();

    // Alternate between the shards, so neither of them holds a contiguous range.
    let sharded = dir.join("sharded");
    fs::create_dir(&sharded).unwrap();
    let mut weight_map = serde_json::Map::new();
    for shard in 0..2 {
        let file = format!("model-{shard}.safetensors");
        let part: Vec<TensorData> = tensors.iter().skip(shard).step_by(2).cloned().collect();
        write_safetensors(&sharded.join(&file), &part, None).unwrap();
        for tensor in part {
            weight_map.insert(tensor.name, file.clone().into());
        }
    }
    fs::write(
        sharded.join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": weight_map }).to_string(),
    )
    .unwrap();

    for (tag, model) in [("single", single), ("sharded", sharded)] {
        let artifacts = export(model, &dir.join(format!("out-{tag}")));
        assert_eq!(artifacts.len(), ALL_TYPES.len());
        for (artifact, quantization) in artifacts.iter().zip(ALL_TYPES) {
            let reference = dir.join("reference.gguf");
            let size = write_gguf(&reference, &tensors, quantization).unwrap();
            let bytes = fs::read(&artifact.path).unwrap();
            assert_eq!(
                bytes,
                fs::read(&reference).unwrap(),
                "{tag} {quantization:?}"
            );
            assert_eq!(artifact.size_bytes, size);
            assert_eq!(bytes.len() as u64, size);

            let (cosine, max_diff) = reference_fidelity(&artifact.path, &tensors);
            assert!((artifact.cosine_similarity - cosine).abs() < 1e-6);
            assert!((artifact.max_abs_diff - max_diff).abs() < 1e-6);
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn streamed_export_keeps_unquantized_tensors_byte_for_byte() {
    let dir = temp_output_dir("passthrough");
    let tensors = mixed_tensors();
    let model = dir.join("model.safetensors");
    write_safetensors(&model, &tensors, None).unwrap();

    for artifact in export(model, &dir.join("out")) {
        let file = read_gguf(artifact.path.as_ref()).unwrap();
        for tensor in &tensors {
            let stored = file.tensor(&tensor.name).unwrap();
            assert_eq!(stored.shape, tensor.shape);
            let quantized = ["a.aligned", "d.f16", "e.f64"].contains(&tensor.name.as_str());
            if quantized {
                assert!(!matches!(stored.dtype, GgufType::Plain(_)));
            } else {
                assert_eq!(stored.dtype, GgufType::Plain(tensor.dtype.clone()));
                assert_eq!(stored.raw, tensor.raw);
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn failed_export_leaves_no_partial_files() {
    let dir = temp_output_dir("failure");
    // The first tensor is written before the second one turns out to be unusable.
    let mut bad = vec![1.0f32; 64];
    bad[40] = f32::NAN;
    let model = dir.join("model.safetensors");
    write_safetensors(
        &model,
        &[
            TensorData::from_f32("a.good", vec![2, 32], &[1.0; 64]),
            TensorData::from_f32("b.bad", vec![2, 32], &bad),
        ],
        None,
    )
    .unwrap();

    let out = dir.join("out");
    let config = CrushConfig {
        model_path: Some(model),
        output_dir: out.clone(),
        ..CrushConfig::default()
    };
    assert!(run_gguf_export(&config).is_err());
    assert!(fs::read_dir(&out).unwrap().next().is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gguf_writer_rejects_data_that_does_not_match_the_header() {
    let dir = temp_output_dir("writer");
    let path = dir.join("model.gguf");
    let infos = [
        TensorInfo::new("a", DType::F32, vec![2, 32], 256),
        TensorInfo::new("b", DType::F32, vec![3], 12),
    ];
    let create = || GgufWriter::create(&path, &infos, GgufQuantization::Q8_0).unwrap();

    let mut writer = create();
    assert!(writer.push(&[0; 12]).is_err(), "wrong length");

    let mut writer = create();
    writer.push(&[0; 256]).unwrap();
    assert!(writer.finish().unwrap_err().contains("'b'"));

    let mut writer = create();
    writer.push(&[0; 256]).unwrap();
    writer.push(&[0; 12]).unwrap();
    assert!(writer.push(&[0; 12]).is_err(), "more than declared");

    // Problems the metadata already shows are reported before a file is created.
    let untouched = dir.join("untouched.gguf");
    for bad in [
        vec![],
        vec![infos[0].clone(), infos[0].clone()],
        vec![TensorInfo::new("x", DType::F32, vec![2, 32], 255)],
        vec![TensorInfo::new("x", DType::BOOL, vec![4], 4)],
    ] {
        assert!(GgufWriter::create(&untouched, &bad, GgufQuantization::Q4_0).is_err());
    }
    assert!(!untouched.exists());

    let _ = fs::remove_dir_all(&dir);
}
