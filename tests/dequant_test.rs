use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crushml::dequant::dequantize_safetensors;
use crushml::engine::{run_crush, CrushConfig, INT4_SHAPES_METADATA_KEY};
use crushml::quantize::{
    cosine_similarity, quantize_fp16_bytes, quantize_int4_packed, quantize_int8_symmetric,
};
use crushml::safetensors::{read_safetensors_with_metadata, write_safetensors, DType, TensorData};

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "crushml_dequant_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sample_weights(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i as f32 * 0.13).sin()) * 0.4 + ((i as f32 * 0.07).cos()) * 0.15)
        .collect()
}

fn f32_from_raw(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn roundtrip_dequant_all_formats_and_passthrough() {
    let dir = temp_dir("roundtrip");
    let input = dir.join("quantized.safetensors");
    let output = dir.join("restored.safetensors");

    let fp16_orig = sample_weights(64);
    let int8_tensor_orig = sample_weights(64);
    let int8_channel_orig = sample_weights(64);
    let int4_orig = sample_weights(64);

    let fp16_raw = quantize_fp16_bytes(&fp16_orig);
    let q8_tensor = quantize_int8_symmetric(&int8_tensor_orig, &[8, 8], false);
    let q8_channel = quantize_int8_symmetric(&int8_channel_orig, &[8, 8], true);
    let q4 = quantize_int4_packed(&int4_orig, 32);

    let i64_raw: Vec<u8> = [1i64, -2, 3, 42]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let bool_raw = vec![1u8, 0, 1, 1];
    let unscaled_u8_raw = vec![7u8, 8, 9, 10];
    let orphan_scale_raw = TensorData::from_f32("orphan.scale", vec![1], &[0.5]).raw;

    let tensors = vec![
        TensorData {
            name: "w_fp16".into(),
            dtype: DType::F16,
            shape: vec![8, 8],
            raw: fp16_raw,
        },
        TensorData {
            name: "w_int8_t".into(),
            dtype: DType::I8,
            shape: vec![8, 8],
            raw: q8_tensor.data.iter().map(|&v| v as u8).collect(),
        },
        TensorData::from_f32("w_int8_t.scale", vec![1], &q8_tensor.scales),
        // Intentionally place the scale tensor before the quantized tensor to test ordering.
        TensorData::from_f32(
            "w_int8_c.scale",
            vec![q8_channel.scales.len()],
            &q8_channel.scales,
        ),
        TensorData {
            name: "w_int8_c".into(),
            dtype: DType::I8,
            shape: vec![8, 8],
            raw: q8_channel.data.iter().map(|&v| v as u8).collect(),
        },
        TensorData {
            name: "w_int4".into(),
            dtype: DType::U8,
            shape: vec![q4.packed.len()],
            raw: q4.packed.clone(),
        },
        TensorData::from_f32("w_int4.scale", vec![q4.scales.len()], &q4.scales),
        TensorData {
            name: "ids".into(),
            dtype: DType::I64,
            shape: vec![4],
            raw: i64_raw.clone(),
        },
        TensorData {
            name: "mask".into(),
            dtype: DType::BOOL,
            shape: vec![4],
            raw: bool_raw.clone(),
        },
        TensorData {
            name: "flags".into(),
            dtype: DType::U8,
            shape: vec![4],
            raw: unscaled_u8_raw.clone(),
        },
        TensorData {
            name: "orphan.scale".into(),
            dtype: DType::F32,
            shape: vec![1],
            raw: orphan_scale_raw.clone(),
        },
    ];

    let mut metadata = BTreeMap::new();
    metadata.insert("author".into(), "crushml-test".into());
    metadata.insert("crushml_variant".into(), "mixed".into());
    write_safetensors(&input, &tensors, Some(metadata.clone())).unwrap();

    let run = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args([
            "dequant",
            input.to_str().unwrap(),
            "-o",
            output.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("failed to execute crushml dequant");

    assert!(
        run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let summary: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(summary["dequantized_fp16"], 1);
    assert_eq!(summary["dequantized_int8"], 2);
    assert_eq!(summary["dequantized_int4"], 1);
    assert_eq!(summary["passthrough"], 4);

    let restored = read_safetensors_with_metadata(&output).unwrap();
    assert_eq!(restored.metadata, metadata);
    let by_name: BTreeMap<&str, &TensorData> = restored
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();

    assert!(!by_name.contains_key("w_int8_t.scale"));
    assert!(!by_name.contains_key("w_int8_c.scale"));
    assert!(!by_name.contains_key("w_int4.scale"));

    let check_close = |name: &str, orig: &[f32], min_cos: f64| {
        let t = by_name[name];
        assert_eq!(t.dtype, DType::F32, "{name} should be F32");
        let vals = f32_from_raw(&t.raw);
        assert_eq!(vals.len(), orig.len(), "{name} element count mismatch");
        let cos = cosine_similarity(orig, &vals);
        assert!(cos >= min_cos, "{name} cosine similarity too low: {cos}");
    };

    check_close("w_fp16", &fp16_orig, 0.9999);
    check_close("w_int8_t", &int8_tensor_orig, 0.999);
    check_close("w_int8_c", &int8_channel_orig, 0.999);
    check_close("w_int4", &int4_orig, 0.98);

    assert_eq!(by_name["ids"].dtype, DType::I64);
    assert_eq!(by_name["ids"].raw, i64_raw);
    assert_eq!(by_name["mask"].dtype, DType::BOOL);
    assert_eq!(by_name["mask"].raw, bool_raw);
    assert_eq!(by_name["flags"].dtype, DType::U8);
    assert_eq!(by_name["flags"].raw, unscaled_u8_raw);
    assert_eq!(by_name["orphan.scale"].raw, orphan_scale_raw);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn roundtrip_dequant_custom_block_size_and_validation() {
    let dir = temp_dir("blocksize");
    let input = dir.join("int4_bs16.safetensors");
    let output = dir.join("restored_bs16.safetensors");

    let orig = sample_weights(48);
    let q4 = quantize_int4_packed(&orig, 16);
    let tensors = vec![
        TensorData {
            name: "w".into(),
            dtype: DType::U8,
            shape: vec![q4.packed.len()],
            raw: q4.packed,
        },
        TensorData::from_f32("w.scale", vec![q4.scales.len()], &q4.scales),
    ];
    write_safetensors(&input, &tensors, None).unwrap();

    // Wrong block size fails with a descriptive error.
    let err = dequantize_safetensors(&input, &output, 32).unwrap_err();
    assert!(err.contains("scale"), "unexpected error: {err}");

    // Block size < 8 is rejected.
    let err = dequantize_safetensors(&input, &output, 4).unwrap_err();
    assert!(err.contains("at least 8"), "unexpected error: {err}");

    let summary = dequantize_safetensors(&input, &output, 16).unwrap();
    assert_eq!(summary.dequantized_int4, 1);

    let restored = read_safetensors_with_metadata(&output).unwrap();
    let vals = f32_from_raw(&restored.tensors[0].raw);
    assert!(cosine_similarity(&orig, &vals) >= 0.98);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_crush_int4_preserves_multidim_and_odd_shapes() {
    let dir = temp_dir("int4_shapes");
    let source = dir.join("model.safetensors");
    let out_dir = dir.join("out");
    let restored_path = dir.join("restored.safetensors");

    let even_2d = sample_weights(32); // [4, 8]
    let odd_2d = sample_weights(15); // [3, 5] -> 8 packed bytes (1 padding nibble)
    let odd_1d = sample_weights(17); // [17] across block_size=16 boundary -> 9 packed bytes, 2 scales

    let tensors = vec![
        TensorData::from_f32("even_2d", vec![4, 8], &even_2d),
        TensorData::from_f32("odd_2d", vec![3, 5], &odd_2d),
        TensorData::from_f32("odd_1d", vec![17], &odd_1d),
    ];
    write_safetensors(&source, &tensors, None).unwrap();

    let cfg = CrushConfig {
        model_path: Some(source),
        output_dir: out_dir,
        int4_block_size: 16,
        ..Default::default()
    };
    let result = run_crush(&cfg).unwrap();
    let int4_path = PathBuf::from(
        &result
            .variants
            .iter()
            .find(|v| v.variant == "int4_packed")
            .expect("int4_packed variant missing")
            .artifact,
    );

    let int4_file = read_safetensors_with_metadata(&int4_path).unwrap();
    let raw_shapes = int4_file
        .metadata
        .get(INT4_SHAPES_METADATA_KEY)
        .expect("missing crushml_int4_shapes metadata");
    let shapes: BTreeMap<String, Vec<usize>> = serde_json::from_str(raw_shapes).unwrap();
    assert_eq!(shapes.get("even_2d"), Some(&vec![4, 8]));
    assert_eq!(shapes.get("odd_2d"), Some(&vec![3, 5]));
    assert_eq!(shapes.get("odd_1d"), Some(&vec![17]));

    let summary = dequantize_safetensors(&int4_path, &restored_path, 16).unwrap();
    assert_eq!(summary.dequantized_int4, 3);

    let restored = read_safetensors_with_metadata(&restored_path).unwrap();
    let by_name: BTreeMap<&str, &TensorData> = restored
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();

    for (name, expected_shape, orig) in [
        ("even_2d", vec![4, 8], &even_2d),
        ("odd_2d", vec![3, 5], &odd_2d),
        ("odd_1d", vec![17], &odd_1d),
    ] {
        let t = by_name[name];
        assert_eq!(t.dtype, DType::F32);
        assert_eq!(t.shape, expected_shape, "{name} shape mismatch");
        let vals = f32_from_raw(&t.raw);
        assert_eq!(vals.len(), orig.len(), "{name} element count mismatch");
        assert!(cosine_similarity(orig, &vals) >= 0.98);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn legacy_int4_without_metadata_falls_back_to_1d() {
    let dir = temp_dir("int4_legacy");
    let input = dir.join("legacy.safetensors");
    let output = dir.join("restored.safetensors");

    let orig = sample_weights(15); // packed into 8 bytes -> legacy 1D fallback has 16 elements
    let q4 = quantize_int4_packed(&orig, 32);
    let tensors = vec![
        TensorData {
            name: "w".into(),
            dtype: DType::U8,
            shape: vec![q4.packed.len()],
            raw: q4.packed,
        },
        TensorData::from_f32("w.scale", vec![q4.scales.len()], &q4.scales),
    ];
    write_safetensors(&input, &tensors, None).unwrap();

    let summary = dequantize_safetensors(&input, &output, 32).unwrap();
    assert_eq!(summary.dequantized_int4, 1);

    let restored = read_safetensors_with_metadata(&output).unwrap();
    assert_eq!(restored.tensors[0].shape, vec![16]);
    assert_eq!(f32_from_raw(&restored.tensors[0].raw).len(), 16);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn invalid_int4_shape_metadata_is_rejected() {
    let dir = temp_dir("int4_bad_meta");
    let mismatch = dir.join("mismatch.safetensors");
    let malformed = dir.join("malformed.safetensors");
    let output = dir.join("out.safetensors");

    let q4 = quantize_int4_packed(&sample_weights(15), 32);
    let tensors = vec![
        TensorData {
            name: "w".into(),
            dtype: DType::U8,
            shape: vec![q4.packed.len()],
            raw: q4.packed,
        },
        TensorData::from_f32("w.scale", vec![q4.scales.len()], &q4.scales),
    ];

    let mut bad_shape = BTreeMap::new();
    bad_shape.insert(
        INT4_SHAPES_METADATA_KEY.to_string(),
        r#"{"w":[10,10]}"#.to_string(),
    );
    write_safetensors(&mismatch, &tensors, Some(bad_shape)).unwrap();
    let err = dequantize_safetensors(&mismatch, &output, 32).unwrap_err();
    assert!(
        err.contains("does not match packed byte length"),
        "unexpected error: {err}"
    );

    let mut bad_json = BTreeMap::new();
    bad_json.insert(
        INT4_SHAPES_METADATA_KEY.to_string(),
        "{not-json".to_string(),
    );
    write_safetensors(&malformed, &tensors, Some(bad_json)).unwrap();
    let err = dequantize_safetensors(&malformed, &output, 32).unwrap_err();
    assert!(
        err.contains(INT4_SHAPES_METADATA_KEY),
        "unexpected error: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}
