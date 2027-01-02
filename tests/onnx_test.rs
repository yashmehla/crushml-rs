use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crushml::engine::{run_crush, CrushConfig};
use crushml::onnx::{
    quantize_model, read_initializers, read_weights, Precision, FLOAT, FLOAT16, INT8,
};
use half::f16;

// A minimal protobuf encoder, independent of the one under test.

fn varint(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    out
}

fn uint(number: u64, v: u64) -> Vec<u8> {
    [varint(number << 3), varint(v)].concat()
}

fn bytes(number: u64, b: &[u8]) -> Vec<u8> {
    [varint(number << 3 | 2), varint(b.len() as u64), b.to_vec()].concat()
}

fn tensor(name: &str, data_type: i32, dims: &[u64], data: Vec<u8>) -> Vec<u8> {
    let mut out: Vec<u8> = dims.iter().flat_map(|&d| uint(1, d)).collect();
    out.extend(uint(2, data_type as u64));
    out.extend(bytes(8, name.as_bytes()));
    out.extend(data);
    out
}

fn raw_f32(values: &[f32]) -> Vec<u8> {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes(9, &raw)
}

fn value_info(name: &str) -> Vec<u8> {
    bytes(1, name.as_bytes())
}

fn model(opset: u64, initializers: &[Vec<u8>], inputs: &[&str]) -> Vec<u8> {
    let node = [bytes(1, b"x"), bytes(2, b"y"), bytes(4, b"Identity")].concat();
    let mut graph = bytes(1, &node);
    for t in initializers {
        graph.extend(bytes(5, t));
    }
    graph.extend(bytes(11, &value_info("x")));
    for name in inputs {
        graph.extend(bytes(11, &value_info(name)));
    }
    graph.extend(bytes(12, &value_info("y")));
    [
        uint(1, 8),
        bytes(7, &graph),
        bytes(8, &uint(2, opset)),
        bytes(2, b"crushml-test"),
    ]
    .concat()
}

const W: [f32; 6] = [0.5, -1.0, 0.25, 0.001, 0.002, -0.004];

/// `w` uses `raw_data`, `packed` uses `float_data`, `half` uses `int32_data`.
fn sample() -> Vec<u8> {
    let floats: Vec<u8> = W.iter().flat_map(|v| v.to_le_bytes()).collect();
    let halves: Vec<u8> = W
        .iter()
        .flat_map(|&v| varint(u64::from(f16::from_f32(v).to_bits())))
        .collect();
    model(
        17,
        &[
            tensor("w", FLOAT, &[2, 3], raw_f32(&W)),
            tensor("packed", FLOAT, &[3, 2], bytes(4, &floats)),
            tensor("half", FLOAT16, &[2, 3], bytes(5, &halves)),
            tensor("bias", FLOAT, &[3], raw_f32(&[1e-12, 2.0, 3.0])),
            tensor("default", FLOAT, &[1, 2], raw_f32(&[1.0, 2.0])),
        ],
        &["default"],
    )
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("crushml-onnx-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn assert_close(a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tolerance, "{x} vs {y}");
    }
}

#[test]
fn decodes_f32_and_f16_initializers() {
    let tensors = read_initializers(&sample()).unwrap();
    let by_name = |n: &str| tensors.iter().find(|t| t.name == n).unwrap();
    assert_eq!(by_name("w").values.as_deref(), Some(&W[..]));
    assert_eq!(by_name("packed").values.as_deref(), Some(&W[..]));
    assert_close(by_name("half").values.as_deref().unwrap(), &W, 1e-3);
    assert!(by_name("w").quantizable && by_name("half").quantizable);
    assert!(!by_name("bias").quantizable);
    assert!(!by_name("default").quantizable);
}

#[test]
fn rewritten_models_keep_names_and_values() {
    let original = sample();
    for precision in [
        Precision::Fp16,
        Precision::Int8Tensor,
        Precision::Int8Channel,
    ] {
        let out = quantize_model(&original, precision).unwrap();
        let weights = read_weights(&out).unwrap();
        // Largest absolute value is 1.0, so one INT8 step is 1/127.
        for name in ["w", "packed", "half"] {
            assert_close(&weights[name], &W, 1.0 / 127.0);
        }
        assert_eq!(weights["bias"], [1e-12, 2.0, 3.0]);
        assert_eq!(weights["default"], [1.0, 2.0]);

        let tensors = read_initializers(&out).unwrap();
        assert!(tensors.iter().all(|t| t.name != "w"));
        let stored = if precision == Precision::Fp16 {
            FLOAT16
        } else {
            INT8
        };
        assert!(tensors
            .iter()
            .any(|t| t.name.starts_with("w__") && t.data_type == stored));
    }
}

#[test]
fn float16_weights_are_read_back_rounded_to_float16() {
    let out = quantize_model(&sample(), Precision::Int8Tensor).unwrap();
    for &v in &read_weights(&out).unwrap()["half"] {
        assert_eq!(v, f16::from_f32(v).to_f32());
    }
}

#[test]
fn per_channel_scales_are_finer_than_per_tensor() {
    let original = sample();
    let error = |precision| {
        let out = quantize_model(&original, precision).unwrap();
        (read_weights(&out).unwrap()["w"][3] - W[3]).abs()
    };
    assert!(error(Precision::Int8Channel) < error(Precision::Int8Tensor));
}

#[test]
fn old_versions_are_rejected() {
    let weights = [tensor("w", FLOAT, &[2, 3], raw_f32(&W))];
    let old = model(12, &weights, &[]);
    assert!(quantize_model(&old, Precision::Int8Tensor).is_ok());
    let err = quantize_model(&old, Precision::Int8Channel).unwrap_err();
    assert!(err.contains("opset 13"), "{err}");
    assert!(quantize_model(&model(9, &weights, &[]), Precision::Int8Tensor).is_err());
    assert!(quantize_model(&model(8, &weights, &[]), Precision::Fp16).is_err());
}

#[test]
fn hostile_input_is_rejected_without_panicking() {
    let bad = |t: Vec<u8>| read_initializers(&model(17, &[t], &[])).unwrap_err();
    // Shape larger than the data, overflowing shape, negative dimension.
    bad(tensor("w", FLOAT, &[1 << 40, 1 << 10], raw_f32(&W)));
    bad(tensor("w", FLOAT, &[u64::MAX / 2, 4], raw_f32(&W)));
    bad(tensor("w", FLOAT, &[u64::MAX, 1], raw_f32(&W)));
    let external = bad(tensor("w", FLOAT, &[2, 3], uint(14, 1)));
    assert!(external.contains("external"), "{external}");
    let w = tensor("w", FLOAT, &[2, 3], raw_f32(&W));
    assert!(read_initializers(&model(17, &[w.clone(), w], &[])).is_err());
    // A field claiming to be longer than the file.
    assert!(read_initializers(&[varint(7 << 3 | 2), varint(u64::MAX)].concat()).is_err());

    let good = sample();
    for end in 0..good.len() {
        let _ = read_initializers(&good[..end]);
        let _ = read_weights(&good[..end]);
    }
    let quantized = quantize_model(&good, Precision::Int8Channel).unwrap();
    for source in [&good, &quantized] {
        for i in 0..source.len() {
            for value in [0x00, 0x01, 0x7f, 0x80, 0xff] {
                let mut mutated = source.clone();
                mutated[i] = value;
                let _ = read_initializers(&mutated);
                let _ = read_weights(&mutated);
                let _ = quantize_model(&mutated, Precision::Int8Channel);
            }
        }
    }
}

fn config(input: &Path, out: &Path) -> CrushConfig {
    CrushConfig {
        model_path: Some(input.to_path_buf()),
        output_dir: out.to_path_buf(),
        ..CrushConfig::default()
    }
}

#[test]
fn run_reports_metrics_that_match_the_written_models() {
    let dir = temp_dir("run");
    let input = dir.join("model.onnx");
    fs::write(&input, sample()).unwrap();
    let result = run_crush(&config(&input, &dir.join("out"))).unwrap();

    assert_eq!(result.backend, "rust-onnx");
    let names: Vec<_> = result.variants.iter().map(|v| v.variant.as_str()).collect();
    assert_eq!(
        names,
        ["fp32_baseline", "fp16", "int8_tensor", "int8_channel"]
    );

    let saved: crushml::CrushResult =
        serde_json::from_str(&fs::read_to_string(&result.results_path).unwrap()).unwrap();
    let base = read_weights(&sample()).unwrap();
    for v in &saved.variants {
        let decoded = read_weights(&fs::read(&v.artifact).unwrap()).unwrap();
        let (mut dot, mut a, mut b, mut max) = (0.0_f64, 0.0, 0.0, 0.0_f64);
        for name in ["w", "packed", "half"] {
            for (&x, &y) in base[name].iter().zip(&decoded[name]) {
                let (x, y) = (f64::from(x), f64::from(y));
                dot += x * y;
                a += x * x;
                b += y * y;
                max = max.max((x - y).abs());
            }
        }
        assert!((v.cosine_sim - dot / (a.sqrt() * b.sqrt())).abs() < 2e-6);
        assert!((v.max_abs_diff - max).abs() < 2e-6);
    }
    let ts = fs::read_to_string(&result.ts_snippet_path).unwrap();
    assert!(ts.contains(".onnx") && !ts.contains(".onnx.onnx"));

    let bundle = dir.join("bundle");
    let status = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["bundle", &result.results_path, "--variant", "fp16", "-o"])
        .arg(&bundle)
        .status()
        .unwrap();
    assert!(status.success());
    let rs = fs::read_to_string(bundle.join("infer.rs")).unwrap();
    assert!(rs.contains("crushml::onnx"));
    let ts = fs::read_to_string(bundle.join("infer.ts")).unwrap();
    assert!(ts.contains("model_fp16.onnx") && !ts.contains(".onnx.onnx"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn run_rejects_options_that_do_not_apply() {
    let dir = temp_dir("options");
    let input = dir.join("model.onnx");
    fs::write(&input, sample()).unwrap();
    let mut cfg = config(&input, &dir.join("out"));
    cfg.int4_clip_search = true;
    assert!(run_crush(&cfg).is_err());
    cfg.int4_clip_search = false;
    cfg.keep_fp16 = vec!["head".into()];
    assert!(run_crush(&cfg).is_err());
    cfg.keep_fp16.clear();
    assert!(crushml::engine::run_gguf_export(&cfg).is_err());
    // SAFETY: `.onnx` input is rejected before anything is mapped.
    assert!(unsafe { crushml::run_crush_mmap(&cfg) }.is_err());
    fs::remove_dir_all(dir).unwrap();
}
