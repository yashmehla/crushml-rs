use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crushml::engine::{run_crush, CrushConfig};
use crushml::quantize::{
    cosine_similarity, dequantize_fp16_bytes, dequantize_int4_packed, dequantize_int8,
    quantize_fp16_bytes, quantize_int4_packed, quantize_int8_symmetric,
};
use crushml::safetensors::{
    read_safetensors, read_safetensors_with_metadata, write_safetensors, DType, TensorData,
};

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
fn test_fp16_int8_int4_roundtrips() {
    let weights: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.015).collect();
    let shape = vec![8, 16];

    let fp16_b = quantize_fp16_bytes(&weights);
    let fp16_r = dequantize_fp16_bytes(&fp16_b);
    assert!(cosine_similarity(&weights, &fp16_r) > 0.9999);

    let q8 = quantize_int8_symmetric(&weights, &shape, true);
    let r8 = dequantize_int8(&q8, &shape);
    assert!(cosine_similarity(&weights, &r8) > 0.9995);

    let q4 = quantize_int4_packed(&weights, 32);
    let r4 = dequantize_int4_packed(&q4, 32);
    assert!(cosine_similarity(&weights, &r4) > 0.985);
}

#[test]
fn test_safetensors_read_write_roundtrip() {
    let dir = TempDir::new("crushml_st");
    let path = dir.path().join("model.safetensors");
    let t1 = TensorData::from_f32(
        "w",
        vec![2, 4],
        &[1.0, -2.0, 3.5, 0.25, 0.0, 1.5, -0.5, 4.0],
    );
    let written = write_safetensors(&path, &[t1], None).unwrap();
    assert!(written > 32);

    let parsed = read_safetensors(&path).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].name, "w");
    assert_eq!(parsed[0].shape, vec![2, 4]);
    let vals = parsed[0].to_f32().unwrap();
    assert!((vals[2] - 3.5).abs() < 1e-6);
}

#[test]
fn test_preserves_i64_tensors_like_huggingface_position_ids() {
    let dir = tempfile_or_temp("crushml_i64");
    let model_path = dir.path().join("hf.safetensors");
    let weights = TensorData::from_f32("proj.weight", vec![4, 8], &[0.1; 32]);
    let pos_ids = TensorData {
        name: "embeddings.position_ids".into(),
        dtype: DType::I64,
        shape: vec![1, 4],
        raw: [0_i64, 1, 2, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    };
    write_safetensors(&model_path, &[weights, pos_ids], None).unwrap();

    let out_dir = dir.path().join("out");
    let res = run_crush(&CrushConfig {
        model_path: Some(model_path),
        output_dir: out_dir,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(res.tensor_count, 2);
    let compressed = read_safetensors(Path::new(&res.best_artifact_path)).unwrap();
    assert!(compressed
        .iter()
        .any(|t| t.name == "embeddings.position_ids" && t.dtype == DType::I64));
}

fn tempfile_or_temp(prefix: &str) -> TempDir {
    TempDir::new(prefix)
}

#[test]
fn test_demo_sweep_generates_all_artifacts() {
    let dir = TempDir::new("crushml_demo");
    let cfg = CrushConfig {
        output_dir: dir.path().to_path_buf(),
        demo: true,
        max_cosine_drop: 0.02,
        ..Default::default()
    };
    let res = run_crush(&cfg).unwrap();
    assert_eq!(res.variants.len(), 5);
    assert!(res.compression_ratio > 1.5);
    assert!(Path::new(&res.best_artifact_path).exists());
    assert!(Path::new(&res.rust_snippet_path).exists());
    assert!(Path::new(&res.ts_snippet_path).exists());
    assert!(Path::new(&res.report_path).exists());
    assert!(Path::new(&res.results_path).exists());
}

#[test]
fn test_preserves_safetensors_metadata_across_quantization() {
    let dir = TempDir::new("crushml_meta");
    let model_path = dir.path().join("meta.safetensors");
    let weights = TensorData::from_f32("proj.weight", vec![4, 8], &[0.1; 32]);
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    meta.insert("source".to_string(), "unit-test".to_string());
    write_safetensors(&model_path, &[weights], Some(meta)).unwrap();

    let parsed = read_safetensors_with_metadata(&model_path).unwrap();
    assert_eq!(
        parsed.metadata.get("format").map(String::as_str),
        Some("pt")
    );
    assert_eq!(
        parsed.metadata.get("source").map(String::as_str),
        Some("unit-test")
    );

    let out_dir = dir.path().join("out");
    let res = run_crush(&CrushConfig {
        model_path: Some(model_path),
        output_dir: out_dir,
        ..Default::default()
    })
    .unwrap();
    let best = read_safetensors_with_metadata(Path::new(&res.best_artifact_path)).unwrap();
    assert_eq!(best.metadata.get("format").map(String::as_str), Some("pt"));
    assert_eq!(
        best.metadata.get("source").map(String::as_str),
        Some("unit-test")
    );
    assert_eq!(
        best.metadata.get("crushml_variant").map(String::as_str),
        Some(res.recommended_variant.as_str())
    );
    assert_eq!(
        best.metadata.get("crushml_version").map(String::as_str),
        Some(env!("CARGO_PKG_VERSION"))
    );
}
