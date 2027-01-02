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
fn strip_metadata_keeps_user_keys_and_reconstructed_int4_tensor() {
    let dir = temp_dir("strip_metadata");
    let input = dir.join("int4.safetensors");
    let output = dir.join("f32.safetensors");
    let stripped = dir.join("stripped.safetensors");

    let weights = sample_weights(15);
    let q = quantize_int4_packed(&weights, 32);
    let tensors = [
        TensorData {
            name: "w".into(),
            dtype: DType::U8,
            shape: vec![q.packed.len()],
            raw: q.packed,
        },
        TensorData::from_f32("w.scale", vec![q.scales.len()], &q.scales),
    ];
    let user_keys = BTreeMap::from([
        ("author".into(), "example".into()),
        ("crushml".into(), "not a prefixed key".into()),
    ]);
    let mut metadata = user_keys.clone();
    metadata.insert("crushml_variant".into(), "int4_packed".into());
    metadata.insert(INT4_SHAPES_METADATA_KEY.into(), r#"{"w":[3,5]}"#.into());
    write_safetensors(&input, &tensors, Some(metadata.clone())).unwrap();

    for (path, args) in [(&output, &[][..]), (&stripped, &["--strip-metadata"][..])] {
        let run = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .arg("dequant")
            .arg(&input)
            .arg("-o")
            .arg(path)
            .args(args)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
    }

    let default = read_safetensors_with_metadata(&output).unwrap();
    let clean = read_safetensors_with_metadata(&stripped).unwrap();
    assert_eq!(default.metadata, metadata);
    assert_eq!(clean.metadata, user_keys);
    assert_eq!(clean.tensors.len(), 1);
    let weight = &clean.tensors[0];
    assert_eq!(weight.name, "w");
    assert_eq!(weight.dtype, DType::F32);
    assert_eq!(weight.shape, [3, 5]);
    assert_eq!(weight.raw, default.tensors[0].raw);
    assert!(cosine_similarity(&weights, &f32_from_raw(&weight.raw)) >= 0.98);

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

// ---------------------------------------------------------------------------
// Issue #138: edge-case validation for scale handling and metadata preservation
// ---------------------------------------------------------------------------

fn i8_tensor(name: &str, shape: Vec<usize>, data: &[i8]) -> TensorData {
    TensorData {
        name: name.into(),
        dtype: DType::I8,
        shape,
        raw: data.iter().map(|&v| v as u8).collect(),
    }
}

fn u8_tensor(name: &str, raw: Vec<u8>) -> TensorData {
    let len = raw.len();
    TensorData {
        name: name.into(),
        dtype: DType::U8,
        shape: vec![len],
        raw,
    }
}

fn by_name(tensors: &[TensorData]) -> BTreeMap<&str, &TensorData> {
    tensors.iter().map(|t| (t.name.as_str(), t)).collect()
}

#[test]
fn orphan_scale_tensors_pass_through_verbatim() {
    let dir = temp_dir("orphan_scales");
    let input = dir.join("orphans.safetensors");
    let output = dir.join("restored.safetensors");

    // `ghost.scale` has no `ghost` tensor at all; `plain.scale` belongs to an F32
    // tensor, which is never quantized, so it must not be consumed either.
    let ghost = TensorData::from_f32("ghost.scale", vec![2], &[0.25, 0.5]);
    let plain = TensorData::from_f32("plain.scale", vec![1], &[3.0]);
    let plain_base = TensorData::from_f32("plain", vec![3], &[1.0, 2.0, 3.0]);
    let bare_scale = TensorData::from_f32(".scale", vec![1], &[7.0]);
    let tensors = vec![
        ghost.clone(),
        plain_base.clone(),
        plain.clone(),
        bare_scale.clone(),
    ];
    write_safetensors(&input, &tensors, None).unwrap();

    let summary = dequantize_safetensors(&input, &output, 32).unwrap();
    assert_eq!(summary.input_tensors, 4);
    assert_eq!(summary.output_tensors, 4);
    assert_eq!(summary.passthrough, 4);
    assert_eq!(summary.dequantized_int8 + summary.dequantized_int4, 0);

    let restored = read_safetensors_with_metadata(&output).unwrap();
    assert_eq!(restored.tensors.len(), 4);
    for expected in [&ghost, &plain_base, &plain, &bare_scale] {
        let got = restored
            .tensors
            .iter()
            .find(|t| t.name == expected.name)
            .unwrap_or_else(|| panic!("{} missing from output", expected.name));
        assert_eq!(got.dtype, expected.dtype, "{} dtype", expected.name);
        assert_eq!(got.shape, expected.shape, "{} shape", expected.name);
        assert_eq!(got.raw, expected.raw, "{} bytes", expected.name);
    }
    let mut names: Vec<&str> = restored.tensors.iter().map(|t| t.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, vec![".scale", "ghost.scale", "plain", "plain.scale"]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn scales_stored_before_their_base_tensor_are_consumed() {
    let dir = temp_dir("scale_first");
    let input = dir.join("scale_first.safetensors");
    let output = dir.join("restored.safetensors");

    let int8_orig = sample_weights(64);
    let int8_ch_orig = sample_weights(32);
    let int4_orig = sample_weights(40);
    let q8 = quantize_int8_symmetric(&int8_orig, &[8, 8], false);
    let q8c = quantize_int8_symmetric(&int8_ch_orig, &[4, 8], true);
    let q4 = quantize_int4_packed(&int4_orig, 32);

    let tensors = vec![
        TensorData::from_f32("a.scale", vec![q8.scales.len()], &q8.scales),
        TensorData::from_f32("b.scale", vec![q8c.scales.len()], &q8c.scales),
        TensorData::from_f32("c.scale", vec![q4.scales.len()], &q4.scales),
        i8_tensor("a", vec![8, 8], &q8.data),
        i8_tensor("b", vec![4, 8], &q8c.data),
        u8_tensor("c", q4.packed.clone()),
        // An orphan that also precedes everything else stays.
        TensorData::from_f32("zz.scale", vec![1], &[1.5]),
    ];
    write_safetensors(&input, &tensors, None).unwrap();

    let summary = dequantize_safetensors(&input, &output, 32).unwrap();
    assert_eq!(summary.dequantized_int8, 2);
    assert_eq!(summary.dequantized_int4, 1);
    assert_eq!(summary.passthrough, 1);
    assert_eq!(summary.output_tensors, 4);

    let restored = read_safetensors_with_metadata(&output).unwrap();
    let map = by_name(&restored.tensors);
    for scale in ["a.scale", "b.scale", "c.scale"] {
        assert!(!map.contains_key(scale), "{scale} should be consumed");
    }
    assert!(map.contains_key("zz.scale"));
    for (name, orig, min_cos) in [
        ("a", &int8_orig, 0.999),
        ("b", &int8_ch_orig, 0.999),
        ("c", &int4_orig, 0.98),
    ] {
        let t = map[name];
        assert_eq!(t.dtype, DType::F32);
        let vals = f32_from_raw(&t.raw);
        assert_eq!(vals.len(), orig.len(), "{name} length");
        assert!(cosine_similarity(orig, &vals) >= min_cos, "{name} fidelity");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mismatched_int8_scale_lengths_are_rejected() {
    let dir = temp_dir("int8_bad_scales");
    let output = dir.join("out.safetensors");
    let q8 = quantize_int8_symmetric(&sample_weights(64), &[8, 8], true);

    // Per-channel INT8 expects 1 scale or shape[0] = 8 scales; 3 and 0 are invalid.
    for (label, scales) in [("three", vec![0.1f32, 0.2, 0.3]), ("zero", vec![])] {
        let input = dir.join(format!("int8_{label}.safetensors"));
        let tensors = vec![
            i8_tensor("w", vec![8, 8], &q8.data),
            TensorData::from_f32("w.scale", vec![scales.len()], &scales),
        ];
        write_safetensors(&input, &tensors, None).unwrap();
        let err = dequantize_safetensors(&input, &output, 32).unwrap_err();
        assert!(err.contains("'w'"), "error should name the tensor: {err}");
        assert!(
            err.contains(&format!("has {} scale(s)", scales.len())),
            "unexpected error: {err}"
        );
        assert!(!output.exists(), "no output should be written on error");
    }

    // Scale stored before the base tensor is validated the same way.
    let input = dir.join("int8_scale_first.safetensors");
    let tensors = vec![
        TensorData::from_f32("w.scale", vec![2], &[0.1, 0.2]),
        i8_tensor("w", vec![8, 8], &q8.data),
    ];
    write_safetensors(&input, &tensors, None).unwrap();
    let err = dequantize_safetensors(&input, &output, 32).unwrap_err();
    assert!(err.contains("has 2 scale(s)"), "unexpected error: {err}");

    // A 1D INT8 tensor cannot be per-channel: only a single scale is valid.
    let input = dir.join("int8_1d.safetensors");
    let q1 = quantize_int8_symmetric(&sample_weights(16), &[16], false);
    let tensors = vec![
        i8_tensor("v", vec![16], &q1.data),
        TensorData::from_f32("v.scale", vec![2], &[0.1, 0.2]),
    ];
    write_safetensors(&input, &tensors, None).unwrap();
    let err = dequantize_safetensors(&input, &output, 32).unwrap_err();
    assert!(err.contains("'v'"), "unexpected error: {err}");

    // Scale tensors must be F32.
    let input = dir.join("int8_f16_scale.safetensors");
    let tensors = vec![
        i8_tensor("w", vec![8, 8], &q8.data),
        TensorData {
            name: "w.scale".into(),
            dtype: DType::F16,
            shape: vec![1],
            raw: quantize_fp16_bytes(&[0.5]),
        },
    ];
    write_safetensors(&input, &tensors, None).unwrap();
    let err = dequantize_safetensors(&input, &output, 32).unwrap_err();
    assert!(
        err.contains("must have dtype F32"),
        "unexpected error: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mismatched_fp16_byte_lengths_are_rejected() {
    let dir = temp_dir("fp16_bad_len");
    let output = dir.join("out.safetensors");

    // Odd byte length cannot be F16 data.
    let odd = dir.join("odd.safetensors");
    write_safetensors(
        &odd,
        &[TensorData {
            name: "h".into(),
            dtype: DType::F16,
            shape: vec![3],
            raw: vec![0u8; 5],
        }],
        None,
    )
    .unwrap();
    // Rejected either by the safetensors reader or by dequant itself; either way
    // the error names the tensor and nothing is written.
    let err = dequantize_safetensors(&odd, &output, 32).unwrap_err();
    assert!(err.contains("'h'"), "error should name the tensor: {err}");
    assert!(
        err.contains("odd byte length") || err.contains("byte count mismatch"),
        "unexpected error: {err}"
    );
    assert!(!output.exists(), "no output should be written on error");

    // Byte length disagrees with the declared shape (shape says 8 elements = 16 bytes).
    let short = dir.join("short.safetensors");
    write_safetensors(
        &short,
        &[TensorData {
            name: "h".into(),
            dtype: DType::F16,
            shape: vec![2, 4],
            raw: quantize_fp16_bytes(&sample_weights(6)),
        }],
        None,
    )
    .unwrap();
    let err = dequantize_safetensors(&short, &output, 32).unwrap_err();
    assert!(err.contains("'h'"), "error should name the tensor: {err}");
    assert!(
        err.contains("does not match shape") || err.contains("byte count mismatch"),
        "unexpected error: {err}"
    );
    assert!(!output.exists(), "no output should be written on error");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mismatched_int4_scale_lengths_are_rejected() {
    let dir = temp_dir("int4_bad_scales");
    let output = dir.join("out.safetensors");
    let orig = sample_weights(64); // 64 elements, block_size 32 -> 2 scales
    let q4 = quantize_int4_packed(&orig, 32);
    assert_eq!(q4.scales.len(), 2);

    for (label, scales) in [
        ("one", vec![0.1f32]),
        ("three", vec![0.1, 0.2, 0.3]),
        ("none", vec![]),
    ] {
        let input = dir.join(format!("int4_{label}.safetensors"));
        let tensors = vec![
            TensorData::from_f32("w.scale", vec![scales.len()], &scales),
            u8_tensor("w", q4.packed.clone()),
        ];
        write_safetensors(&input, &tensors, None).unwrap();
        let err = dequantize_safetensors(&input, &output, 32).unwrap_err();
        assert!(err.contains("'w'"), "error should name the tensor: {err}");
        assert!(
            err.contains(&format!("has {} scale(s), expected 2", scales.len())),
            "unexpected error: {err}"
        );
    }

    // With shape metadata, the expected scale count follows the original element count.
    let odd = sample_weights(15); // [3, 5], block_size 16 -> 1 scale
    let q4odd = quantize_int4_packed(&odd, 16);
    let input = dir.join("int4_meta.safetensors");
    let tensors = vec![
        u8_tensor("w", q4odd.packed.clone()),
        TensorData::from_f32("w.scale", vec![2], &[0.1, 0.2]),
    ];
    let mut meta = BTreeMap::new();
    meta.insert(
        INT4_SHAPES_METADATA_KEY.to_string(),
        r#"{"w":[3,5]}"#.to_string(),
    );
    write_safetensors(&input, &tensors, Some(meta)).unwrap();
    let err = dequantize_safetensors(&input, &output, 16).unwrap_err();
    assert!(
        err.contains("has 2 scale(s), expected 1"),
        "unexpected error: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn metadata_is_preserved_verbatim_including_int4_shapes() {
    let dir = temp_dir("metadata");
    let input = dir.join("meta.safetensors");
    let output = dir.join("restored.safetensors");

    let orig = sample_weights(15);
    let q4 = quantize_int4_packed(&orig, 16);
    let fp16 = quantize_fp16_bytes(&sample_weights(8));
    let tensors = vec![
        TensorData {
            name: "h".into(),
            dtype: DType::F16,
            shape: vec![8],
            raw: fp16,
        },
        u8_tensor("w", q4.packed.clone()),
        TensorData::from_f32("w.scale", vec![q4.scales.len()], &q4.scales),
    ];
    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "pt".into());
    meta.insert("note".into(), "unicode ✓ and \"quotes\"".into());
    meta.insert("empty".into(), String::new());
    meta.insert(
        INT4_SHAPES_METADATA_KEY.to_string(),
        r#"{"w":[3,5]}"#.to_string(),
    );
    write_safetensors(&input, &tensors, Some(meta.clone())).unwrap();

    let summary = dequantize_safetensors(&input, &output, 16).unwrap();
    assert_eq!(summary.dequantized_fp16, 1);
    assert_eq!(summary.dequantized_int4, 1);

    let restored = read_safetensors_with_metadata(&output).unwrap();
    assert_eq!(restored.metadata, meta);
    let map = by_name(&restored.tensors);
    assert_eq!(map["w"].shape, vec![3, 5]);
    assert!(!map.contains_key("w.scale"));

    // A file without metadata stays without metadata.
    let plain_in = dir.join("plain.safetensors");
    let plain_out = dir.join("plain_out.safetensors");
    write_safetensors(
        &plain_in,
        &[TensorData::from_f32("p", vec![2], &[1.0, 2.0])],
        None,
    )
    .unwrap();
    dequantize_safetensors(&plain_in, &plain_out, 32).unwrap();
    assert!(read_safetensors_with_metadata(&plain_out)
        .unwrap()
        .metadata
        .is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn metadata_is_preserved_for_passthrough_only_files() {
    let dir = temp_dir("metadata_passthrough");
    let input = dir.join("meta.safetensors");
    let output = dir.join("restored.safetensors");
    let mut meta = BTreeMap::new();
    meta.insert("author".into(), "crushml".into());
    write_safetensors(
        &input,
        &[
            TensorData::from_f32("orphan.scale", vec![1], &[0.5]),
            TensorData::from_f32("w", vec![2], &[1.0, 2.0]),
        ],
        Some(meta.clone()),
    )
    .unwrap();
    let summary = dequantize_safetensors(&input, &output, 32).unwrap();
    assert_eq!(summary.passthrough, 2);
    assert_eq!(
        read_safetensors_with_metadata(&output).unwrap().metadata,
        meta
    );
    let _ = fs::remove_dir_all(&dir);
}
