use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use crushml::diff::{diff_checkpoints, TensorDiff};
use crushml::engine::{run_crush, CrushConfig};
use crushml::onnx::{
    quantize_model, read_initializers, read_tensors, read_weights, validate_rewritten_graph,
    Precision, FLOAT, FLOAT16, INT8, MAX_GRAPH_DEPTH,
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
    model_with(
        opset,
        &[node("Identity", &["x"], "y", &[])],
        initializers,
        inputs,
    )
}

fn node(op: &str, inputs: &[&str], output: &str, attrs: &[(&str, u64)]) -> Vec<u8> {
    let mut out: Vec<u8> = inputs.iter().flat_map(|i| bytes(1, i.as_bytes())).collect();
    out.extend(bytes(2, output.as_bytes()));
    out.extend(bytes(4, op.as_bytes()));
    for (key, value) in attrs {
        out.extend(bytes(
            5,
            &[bytes(1, key.as_bytes()), uint(3, *value)].concat(),
        ));
    }
    out
}

fn model_with(opset: u64, nodes: &[Vec<u8>], initializers: &[Vec<u8>], inputs: &[&str]) -> Vec<u8> {
    let mut graph: Vec<u8> = nodes.iter().flat_map(|n| bytes(1, n)).collect();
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

// --------------------------------------------- Constant nodes and subgraphs

const PRECISIONS: [Precision; 3] = [
    Precision::Fp16,
    Precision::Int8Tensor,
    Precision::Int8Channel,
];

fn constant(output: &str, tensor: &[u8]) -> Vec<u8> {
    let value = [bytes(1, b"value"), bytes(5, tensor), uint(20, 4)].concat();
    [
        bytes(2, output.as_bytes()),
        bytes(3, b"kept_name"),
        bytes(4, b"Constant"),
        bytes(5, &value),
        bytes(6, b"kept doc"),
    ]
    .concat()
}

fn graph(nodes: &[Vec<u8>], initializers: &[Vec<u8>], output: &str) -> Vec<u8> {
    let nodes = nodes.iter().flat_map(|n| bytes(1, n));
    let initializers = initializers.iter().flat_map(|t| bytes(5, t));
    let mut out: Vec<u8> = nodes.chain(initializers).collect();
    out.extend(bytes(12, &value_info(output)));
    out
}

fn if_node(output: &str, then_branch: &[u8], else_branch: &[u8]) -> Vec<u8> {
    let attribute =
        |key: &[u8], g: &[u8]| bytes(5, &[bytes(1, key), bytes(6, g), uint(20, 5)].concat());
    [
        node("If", &["flag"], output, &[]),
        attribute(b"then_branch", then_branch),
        attribute(b"else_branch", else_branch),
    ]
    .concat()
}

/// Both branches have a `w`, and the `then` branch has another `If` with a `Constant`.
fn nested_ifs() -> Vec<u8> {
    let w = |scale: f32| tensor("w", FLOAT, &[2, 3], raw_f32(&W.map(|v| v * scale)));
    let inner = graph(&[constant("c", &w(3.0))], &[], "c");
    let other = graph(&[node("Identity", &["x"], "o", &[])], &[], "o");
    let then_branch = graph(
        &[
            if_node("inner", &inner, &other),
            node("Add", &["w", "inner"], "t", &[]),
        ],
        &[w(1.0)],
        "t",
    );
    let else_branch = graph(&[], &[w(2.0)], "w");
    model_with(17, &[if_node("y", &then_branch, &else_branch)], &[], &[])
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn constant_weights_are_rewritten_in_place() {
    let halves: Vec<u8> = W
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    let shape = constant("shape", &tensor("", 7, &[1], bytes(7, &varint(6))));
    let scalar = constant("scalar", &tensor("", FLOAT, &[], raw_f32(&[0.1])));
    let nan = constant(
        "nan",
        &tensor("", FLOAT, &[1, 2], raw_f32(&[f32::NAN, 1.0])),
    );
    let nodes = [
        node("Relu", &["x"], "before", &[]),
        constant("w", &tensor("ignored", FLOAT, &[2, 3], raw_f32(&W))),
        shape.clone(),
        constant("half", &tensor("", FLOAT16, &[2, 3], bytes(9, &halves))),
        scalar.clone(),
        nan.clone(),
        node("Add", &["w", "half"], "y", &[]),
    ];
    let original = model_with(17, &nodes, &[], &[]);

    let listed: Vec<(String, bool)> = read_initializers(&original)
        .unwrap()
        .into_iter()
        .map(|t| (t.name, t.quantizable))
        .collect();
    let expected = [("w", true), ("half", true), ("nan", false)];
    assert_eq!(listed, expected.map(|(n, q)| (n.to_string(), q)));

    for precision in PRECISIONS {
        let out = quantize_model(&original, precision).unwrap();
        let weights = read_weights(&out).unwrap();
        assert_close(&weights["w"], &W, 1.0 / 127.0);
        assert_close(&weights["half"], &W, 1.0 / 127.0);
        let mut names: Vec<String> = read_tensors(&out)
            .unwrap()
            .into_iter()
            .map(|t| t.name)
            .collect();
        names.sort();
        assert_eq!(names, ["half", "nan", "w"], "{precision:?}");

        // The other nodes are still there, byte for byte and in the same order.
        let position = |n: &[u8]| {
            let n = bytes(1, n);
            out.windows(n.len()).position(|w| w == n).unwrap()
        };
        let kept = [&nodes[0], &shape, &scalar, &nan, &nodes[6]].map(|n| position(n));
        assert!(kept.is_sorted(), "{precision:?}: {kept:?}");
        // So are the name and the description of the rewritten ones.
        let count = |text: &[u8]| out.windows(text.len()).filter(|w| *w == text).count();
        assert_eq!((count(b"kept_name"), count(b"kept doc")), (5, 5));
    }
}

#[test]
fn weights_in_nested_if_branches_are_rewritten() {
    let original = nested_ifs();
    let names = [
        "y:else_branch:w",
        "y:then_branch:inner:then_branch:c",
        "y:then_branch:w",
    ];
    assert!(read_weights(&original).unwrap().keys().eq(names));
    for precision in PRECISIONS {
        let out = quantize_model(&original, precision).unwrap();
        let weights = read_weights(&out).unwrap();
        for (name, scale) in names.iter().zip([2.0, 3.0, 1.0]) {
            assert_close(&weights[*name], &W.map(|v| v * scale), scale / 127.0);
        }
        // The branch without weights and the nodes around the weights are unchanged.
        let other = graph(&[node("Identity", &["x"], "o", &[])], &[], "o");
        assert!(contains(&out, &bytes(6, &other)));
        assert!(contains(&out, &node("Add", &["w", "inner"], "t", &[])));
        assert!(contains(&out, &node("If", &["flag"], "inner", &[])));
    }
}

#[test]
fn added_names_are_new_to_every_graph() {
    // The branch reads `w__fp16` of the main graph, so its own `w` needs another name.
    let w = tensor("w", FLOAT, &[2, 3], raw_f32(&W));
    let branch = graph(&[node("Add", &["w", "w__fp16"], "t", &[])], &[w], "t");
    let original = model_with(
        17,
        &[if_node("y", &branch, &graph(&[], &[], "x"))],
        &[tensor("w__fp16", FLOAT, &[3], raw_f32(&W[..3]))],
        &[],
    );
    let out = quantize_model(&original, Precision::Fp16).unwrap();
    assert!(contains(&out, b"w__fp16_1"));
    let weights = read_weights(&out).unwrap();
    assert_close(&weights["y:then_branch:w"], &W, 1e-3);
    assert_eq!(weights["w__fp16"], W[..3]);
}

#[test]
fn inputs_of_a_subgraph_are_not_rewritten() {
    let w = tensor("w", FLOAT, &[2, 3], raw_f32(&W));
    let mut branch = graph(&[], &[w], "w");
    branch.extend(bytes(11, &value_info("w")));
    let original = model_with(17, &[if_node("y", &branch, &branch)], &[], &[]);
    assert!(read_initializers(&original)
        .unwrap()
        .iter()
        .all(|t| !t.quantizable));
    assert!(quantize_model(&original, Precision::Fp16).is_err());
}

#[test]
fn nesting_is_limited() {
    // The main graph counts as one level.
    let nested = |levels: usize| {
        let w = tensor("w", FLOAT, &[2, 3], raw_f32(&W));
        let mut g = graph(&[constant("c", &w)], &[], "c");
        for _ in 2..levels {
            g = graph(&[if_node("i", &g, &graph(&[], &[], "x"))], &[], "i");
        }
        model_with(17, &[if_node("y", &g, &graph(&[], &[], "x"))], &[], &[])
    };
    let deepest = quantize_model(&nested(MAX_GRAPH_DEPTH), Precision::Int8Tensor).unwrap();
    assert_eq!(read_weights(&deepest).unwrap().len(), 1);

    for levels in [MAX_GRAPH_DEPTH + 1, 2000] {
        let model = nested(levels);
        for error in [
            quantize_model(&model, Precision::Int8Tensor).unwrap_err(),
            read_initializers(&model).unwrap_err(),
            read_weights(&model).unwrap_err(),
            read_tensors(&model).unwrap_err(),
        ] {
            assert!(error.contains("nested more than 32 levels"), "{error}");
        }
    }
}

#[test]
fn a_long_output_name_does_not_multiply() {
    // 1 MB of names would become 20 GB if each of the small tensors repeated them.
    let small = constant("s", &tensor("", 7, &[0], bytes(9, &[])));
    let branch = graph(&vec![small; 20_000], &[], "s");
    let output = "y".repeat(1 << 20);
    let many_tensors = model_with(17, &[if_node(&output, &branch, &branch)], &[], &[]);
    // The same through the name of an attribute with many graphs.
    let graphs = bytes(11, &[]).repeat(20_000);
    let list = bytes(5, &[bytes(1, output.as_bytes()), graphs].concat());
    let many_graphs = model_with(
        17,
        &[[node("Custom", &[], "y", &[]), list].concat()],
        &[],
        &[],
    );
    for model in [many_tensors, many_graphs] {
        let error = read_tensors(&model).unwrap_err();
        assert!(error.contains("too long"), "{error}");
        assert!(read_weights(&model).is_err());
        assert!(quantize_model(&model, Precision::Fp16).is_err());
    }
}

#[test]
fn damaged_subgraphs_are_rejected_without_panicking() {
    let original = nested_ifs();
    let quantized = quantize_model(&original, Precision::Int8Channel).unwrap();
    for source in [&original, &quantized] {
        for i in 0..source.len() {
            for value in [0x00, 0x01, 0x7f, 0x80, 0xff] {
                let mut mutated = source.clone();
                mutated[i] = value;
                let _ = read_tensors(&mutated);
                if let Ok(out) = quantize_model(&mutated, Precision::Int8Channel) {
                    read_weights(&out).unwrap();
                }
            }
        }
    }
}

#[test]
fn run_and_diff_cover_subgraph_weights() {
    let dir = temp_dir("subgraphs");
    let input = dir.join("model.onnx");
    fs::write(&input, nested_ifs()).unwrap();
    let result = run_crush(&config(&input, &dir.join("out"))).unwrap();
    let int8 = result
        .variants
        .iter()
        .find(|v| v.variant == "int8_tensor")
        .unwrap();
    assert!(int8.cosine_sim > 0.999 && int8.cosine_sim < 1.0);

    let rows = diff_checkpoints(&input, Path::new(&int8.artifact)).unwrap();
    assert_eq!(rows.len(), 3);
    let inner = row(&rows, "y:then_branch:inner:then_branch:c");
    assert_eq!(inner.candidate_dtype, Some("I8"));
    fs::remove_dir_all(dir).unwrap();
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

        // The baseline is the input file, which the run doesn't write.
        let digest = (v.variant != "fp32_baseline")
            .then(|| crushml::sha256::file_sha256_hex(Path::new(&v.artifact)).unwrap());
        assert_eq!(v.sha256, digest, "{}", v.variant);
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
fn onnx_keep_patterns_select_only_eligible_weights() {
    let dir = temp_dir("mixed");
    let input = dir.join("model.onnx");
    fs::write(&input, sample()).unwrap();
    for (pattern, matched) in [(" PACK ,half,bias", true), ("missing", false)] {
        let mut cfg = config(&input, &dir.join("out"));
        cfg.keep_fp16 = vec![pattern.into()];
        cfg.skip_1d = true;
        let result = run_crush(&cfg).unwrap();
        if matched {
            assert_eq!(result.fp16_kept_tensors, ["packed", "half"]);
        } else {
            assert!(result.fp16_kept_tensors.is_empty());
        }
        let mut checked = 0;
        for variant in result
            .variants
            .iter()
            .filter(|v| v.variant.starts_with("int8_"))
        {
            let bytes = fs::read(&variant.artifact).unwrap();
            let weights = read_weights(&bytes).unwrap();
            assert_eq!(weights["bias"], [1e-12, 2.0, 3.0]);
            assert_close(&weights["packed"], &W, 1.0 / 127.0);
            let tensors = read_initializers(&bytes).unwrap();
            let stored = |prefix: &str, dtype| {
                tensors
                    .iter()
                    .any(|t| t.name.starts_with(prefix) && t.data_type == dtype)
            };
            assert!(stored("w__", INT8));
            assert!(stored("packed__", if matched { FLOAT16 } else { INT8 }));
            assert!(stored("half", if matched { FLOAT16 } else { INT8 }));
            checked += 1;
        }
        assert_eq!(checked, 2);
    }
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

    assert!(crushml::engine::run_gguf_export(&cfg).is_err());
    // SAFETY: `.onnx` input is rejected before anything is mapped.
    assert!(unsafe { crushml::run_crush_mmap(&cfg) }.is_err());
    fs::remove_dir_all(dir).unwrap();
}

// ---------------------------------------------------------------- crushml diff

/// Write two models and compare them through the library.
fn diff_models(tag: &str, baseline: &[u8], candidate: &[u8]) -> Vec<TensorDiff> {
    let dir = temp_dir(tag);
    let (a, b) = (dir.join("a.onnx"), dir.join("b.ONNX"));
    fs::write(&a, baseline).unwrap();
    fs::write(&b, candidate).unwrap();
    let rows = diff_checkpoints(&a, &b).unwrap();
    fs::remove_dir_all(dir).unwrap();
    rows
}

fn row<'a>(rows: &'a [TensorDiff], name: &str) -> &'a TensorDiff {
    rows.iter().find(|r| r.name == name).unwrap()
}

fn run_diff(a: &Path, b: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("diff")
        .args([a, b])
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn diff_matches_weights_with_the_outputs_of_a_run() {
    let dir = temp_dir("diff-run");
    let input = dir.join("model.onnx");
    fs::write(&input, sample()).unwrap();
    let result = run_crush(&config(&input, &dir.join("out"))).unwrap();

    // 6 values of 4 or 2 bytes, then the INT8 data with its scales and zero points.
    for (variant, dtype, from_f32, from_f16) in [
        ("fp16", "F16", -12, 0),
        ("int8_tensor", "I8", 6 + 4 + 1 - 24, 6 + 4 + 1 - 12),
        ("int8_channel", "I8", 6 + 8 + 2 - 24, 6 + 8 + 2 - 12),
    ] {
        let artifact = &result
            .variants
            .iter()
            .find(|v| v.variant == variant)
            .unwrap()
            .artifact;
        let rows = diff_checkpoints(&input, Path::new(artifact)).unwrap();
        // No row for w__scale and the other tensors behind a weight.
        let names: Vec<_> = rows.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, ["bias", "default", "half", "packed", "w"]);

        for name in ["w", "half"] {
            let r = row(&rows, name);
            assert_eq!(r.candidate_dtype, Some(dtype), "{variant} {name}");
            assert!(r.cosine_similarity.unwrap() > 0.999);
            assert!(r.max_abs_diff.unwrap() <= 1.0 / 127.0);
        }
        assert_eq!(row(&rows, "w").size_delta_bytes, from_f32, "{variant}");
        assert_eq!(row(&rows, "w").exact_match, Some(false));
        assert_eq!(row(&rows, "half").size_delta_bytes, from_f16, "{variant}");
        assert_eq!(row(&rows, "half").exact_match, Some(variant == "fp16"));
        assert_eq!(row(&rows, "bias").exact_match, Some(true));
        assert_eq!(row(&rows, "bias").dtype_changed, Some(false));
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn diff_of_equal_models_has_only_exact_matches() {
    for model in [
        sample(),
        quantize_model(&sample(), Precision::Int8Channel).unwrap(),
    ] {
        let rows = diff_models("diff-equal", &model, &model);
        assert_eq!(rows.len(), 5);
        for r in &rows {
            assert_eq!(r.exact_match, Some(true), "{}", r.name);
            assert_eq!(r.size_delta_bytes, 0);
            assert_eq!(r.sqnr_db, None);
        }
    }
}

#[test]
fn diff_sees_a_changed_storage_type_when_the_values_are_equal() {
    let original = model(
        17,
        &[tensor("w", FLOAT, &[1, 2], raw_f32(&[127.0, 1.0]))],
        &[],
    );
    let quantized = quantize_model(&original, Precision::Int8Tensor).unwrap();
    let rows = diff_models("diff-stored", &original, &quantized);
    let r = row(&rows, "w");
    assert_eq!(r.max_abs_diff, Some(0.0));
    assert_eq!(r.dtype_changed, Some(true));
    assert_eq!(r.exact_match, Some(false));
}

#[test]
fn diff_reads_every_way_to_store_a_tensor() {
    let minus_two = varint((-2_i64) as u64);
    let doubles: Vec<u8> = [1.5_f64, -2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let typed = model(
        17,
        &[
            tensor("i32", 6, &[2], [uint(5, 7), bytes(5, &minus_two)].concat()),
            tensor(
                "i64",
                7,
                &[2],
                bytes(7, &[varint(7), minus_two.clone()].concat()),
            ),
            tensor("u32", 12, &[1], uint(11, 9)),
            tensor("bool", 9, &[2], bytes(5, &[1, 0])),
            tensor("f64", 11, &[2], bytes(10, &doubles)),
        ],
        &[],
    );
    let ints = |v: [i64; 2], width: usize| -> Vec<u8> {
        v.iter()
            .flat_map(|v| v.to_le_bytes()[..width].to_vec())
            .collect()
    };
    let raw = model(
        17,
        &[
            tensor("i32", 6, &[2], bytes(9, &ints([7, -2], 4))),
            tensor("i64", 7, &[2], bytes(9, &ints([7, 3], 8))),
            tensor("u32", 12, &[1], bytes(9, &[9, 0, 0, 0])),
            tensor("bool", 9, &[2], bytes(9, &[1, 0])),
            tensor("f64", 11, &[2], bytes(9, &doubles)),
        ],
        &[],
    );
    let rows = diff_models("diff-typed", &typed, &raw);
    for name in ["i32", "u32", "bool", "f64"] {
        assert_eq!(row(&rows, name).exact_match, Some(true), "{name}");
    }
    assert_eq!(row(&rows, "i64").exact_match, Some(false));
    assert_eq!(row(&rows, "i64").max_abs_diff, Some(5.0));
}

#[test]
fn diff_compares_types_without_numeric_support_by_their_data() {
    let text = |name: &str, s: &[u8]| tensor(name, 8, &[1], bytes(6, s));
    let a = model(17, &[text("same", b"cat"), text("other", b"cat")], &[]);
    let b = model(17, &[text("same", b"cat"), text("other", b"dog")], &[]);
    let rows = diff_models("diff-opaque", &a, &b);
    assert_eq!(row(&rows, "same").baseline_dtype, Some("STRING"));
    assert_eq!(row(&rows, "same").exact_match, Some(true));
    assert_eq!(row(&rows, "other").exact_match, Some(false));

    let number = model(17, &[tensor("same", FLOAT, &[1], raw_f32(&[1.0]))], &[]);
    let rows = diff_models("diff-opaque-type", &a, &number);
    assert_eq!(
        row(&rows, "same").reason,
        Some("unsupported baseline dtype")
    );
}

#[test]
fn diff_reports_missing_and_reshaped_initializers() {
    let a = model(
        17,
        &[
            tensor("gone", FLOAT, &[1], raw_f32(&[1.0])),
            tensor("w", FLOAT, &[2, 3], raw_f32(&W)),
        ],
        &[],
    );
    let b = model(
        17,
        &[
            tensor("added", FLOAT, &[1], raw_f32(&[1.0])),
            tensor("w", FLOAT, &[3, 2], raw_f32(&W)),
        ],
        &[],
    );
    let rows = diff_models("diff-missing", &a, &b);
    assert_eq!(row(&rows, "added").status, "missing_in_baseline");
    assert_eq!(row(&rows, "added").size_delta_bytes, 4);
    assert_eq!(row(&rows, "gone").status, "missing_in_candidate");
    assert_eq!(row(&rows, "w").reason, Some("shape mismatch"));
}

#[test]
fn tensors_behind_a_weight_stay_listed_if_another_node_reads_them() {
    let build = |extra: &[Vec<u8>]| {
        let mut nodes = vec![node(
            "DequantizeLinear",
            &["q", "scale"],
            "w",
            &[("axis", 0)],
        )];
        nodes.extend_from_slice(extra);
        let initializers = [
            tensor("q", INT8, &[1, 2], bytes(9, &[1, 2])),
            tensor("scale", FLOAT, &[], raw_f32(&[0.5])),
        ];
        model_with(17, &nodes, &initializers, &[])
    };
    let names = |model: &[u8]| -> Vec<String> {
        read_tensors(model)
            .unwrap()
            .into_iter()
            .map(|t| t.name)
            .collect()
    };
    assert_eq!(names(&build(&[])), ["w"]);
    let shared = build(&[node("Mul", &["x", "scale"], "y", &[])]);
    assert_eq!(names(&shared), ["w", "scale"]);
    // A cast to an integer type is not a weight.
    let cast = build(&[node("Cast", &["w"], "ids", &[("to", 7)])]);
    assert_eq!(names(&cast), ["w"]);
}

#[test]
fn diff_command_applies_filters_and_limits_to_onnx_models() {
    let dir = temp_dir("diff-cli");
    let (a, b) = (dir.join("a.onnx"), dir.join("b.onnx"));
    fs::write(&a, sample()).unwrap();
    fs::write(
        &b,
        quantize_model(&sample(), Precision::Int8Tensor).unwrap(),
    )
    .unwrap();

    let output = run_diff(&a, &b, &["--json", "--only-changed"]);
    assert!(output.status.success());
    let rows: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let names: Vec<_> = rows
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["half", "packed", "w"]);

    assert!(run_diff(&a, &b, &["--max-abs", "0.01", "--strict"])
        .status
        .success());
    let output = run_diff(&a, &b, &["--max-abs", "0.000001"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("exceeds --max-abs"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn diff_rejects_mixed_formats_and_broken_models() {
    let dir = temp_dir("diff-errors");
    let (onnx, other) = (dir.join("a.onnx"), dir.join("b.safetensors"));
    let broken = dir.join("broken.onnx");
    fs::write(&onnx, sample()).unwrap();
    fs::write(&other, b"never read").unwrap();
    let short = tensor("w", 7, &[2], bytes(9, &[0; 8]));
    fs::write(&broken, model(17, &[short], &[])).unwrap();

    for (a, b) in [(&onnx, &other), (&other, &onnx)] {
        let output = run_diff(a, b, &[]);
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(stderr.contains("can only be compared with another .onnx model"));
    }
    let output = run_diff(&onnx, &broken, &[]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("Candidate: Tensor 'w' data does not match its shape"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn quantization_rejects_duplicate_node_outputs() {
    let nodes = [
        node("Identity", &["x"], "y", &[]),
        node("Neg", &["x"], "y", &[]),
    ];
    let weights = [tensor("w", FLOAT, &[2, 3], raw_f32(&W))];
    let err = quantize_model(&model_with(17, &nodes, &weights, &[]), Precision::Fp16)
        .expect_err("the rewrite returned two producers of 'y'");
    assert!(err.contains("Duplicate") && err.contains("'y'"), "{err}");
}

#[test]
fn validator_preserves_ordered_graph_interfaces_and_all_opset_imports() {
    let wrapped = |inputs: &[&str], outputs: &[&str], imports: &[(&str, u64)]| {
        let mut g: Vec<_> = inputs
            .iter()
            .flat_map(|n| bytes(11, &value_info(n)))
            .collect();
        g.extend(outputs.iter().flat_map(|n| bytes(12, &value_info(n))));
        let mut m = bytes(7, &g);
        for (domain, version) in imports {
            m.extend(bytes(
                8,
                &[bytes(1, domain.as_bytes()), uint(2, *version)].concat(),
            ));
        }
        m
    };
    let domains = [("", 17), ("custom", 3)];
    let original = wrapped(&["a", "b"], &["a", "b"], &domains);
    let check = |i: &[&str], o: &[&str], d: &[(&str, u64)]| {
        validate_rewritten_graph(&original, &wrapped(i, o, d))
    };
    check(&["a", "b"], &["a", "b"], &[("custom", 3), ("", 17)]).unwrap();
    assert!(check(&["b", "a"], &["a", "b"], &domains)
        .unwrap_err()
        .contains("inputs"));
    assert!(check(&["a", "b"], &["b"], &domains)
        .unwrap_err()
        .contains("outputs"));
    for d in [
        vec![("", 17)],
        vec![("", 17), ("custom", 4)],
        vec![("", 17), ("other", 3)],
    ] {
        assert!(check(&["a", "b"], &["a", "b"], &d)
            .unwrap_err()
            .contains("opset imports"));
    }
}

#[test]
fn validator_catches_duplicate_definitions_and_dangling_conversion_inputs() {
    let weight = tensor("w", FLOAT, &[2, 3], raw_f32(&W));
    let original = model(17, std::slice::from_ref(&weight), &[]);
    let check = |nodes: &[Vec<u8>], tensors: &[Vec<u8>]| {
        validate_rewritten_graph(&original, &model_with(17, nodes, tensors, &[]))
    };
    let err = check(&[], &[weight.clone(), weight.clone()]).unwrap_err();
    assert!(err.contains("Duplicate initializer 'w'"), "{err}");
    let err = check(&[node("Identity", &["x"], "w", &[])], &[weight]).unwrap_err();
    assert!(err.contains("Duplicate") && err.contains("'w'"), "{err}");
    for (op, inputs) in [
        ("Cast", vec!["gone"]),
        ("DequantizeLinear", vec!["x", "gone"]),
    ] {
        let err = check(
            &[
                node(op, &inputs, "y", &[]),
                node("Identity", &["x"], "gone", &[]),
            ],
            &[],
        )
        .unwrap_err();
        assert!(
            err.contains(op) && err.contains("undefined input 'gone'"),
            "{err}"
        );
    }
    let err = check(&[node("DequantizeLinear", &["x", ""], "y", &[])], &[]).unwrap_err();
    assert!(err.contains("missing a required input"), "{err}");
}

#[test]
fn validator_respects_subgraph_scopes_sparse_values_and_optional_names() {
    let branch = |input: &str| graph(&[node("Cast", &[input], "b", &[("to", 1)])], &[], "b");
    let identity = graph(&[node("Identity", &["x"], "b", &[])], &[], "b");
    let nested = |left: &[u8], right: &[u8]| {
        let optional_outputs = [
            node("custom_op", &["x"], "tmp", &[]),
            bytes(2, b""),
            bytes(2, b""),
        ]
        .concat();
        let mut g = graph(&[optional_outputs, if_node("y", left, right)], &[], "y");
        g.extend(bytes(11, &value_info("x")));
        g.extend(bytes(
            15,
            &bytes(1, &tensor("sparse", FLOAT, &[1], raw_f32(&[1.0]))),
        ));
        bytes(7, &g)
    };
    let original = nested(&identity, &identity);
    validate_rewritten_graph(&original, &nested(&branch("tmp"), &branch("sparse"))).unwrap();
    let left = graph(
        &[
            node("Identity", &["x"], "private", &[]),
            node("Identity", &["private"], "b", &[]),
        ],
        &[],
        "b",
    );
    let err = validate_rewritten_graph(&original, &nested(&left, &branch("private"))).unwrap_err();
    assert!(err.contains("undefined input 'private'"), "{err}");
    let err =
        validate_rewritten_graph(&original, &nested(&graph(&[], &[], "x"), &identity)).unwrap_err();
    assert!(err.contains("graph outputs"), "{err}");
}
