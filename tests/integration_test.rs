use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use crushml::dequant::dequantize_safetensors;
use crushml::engine::{
    allocate_mixed_precision_budget, estimate_sweep_footprint, quantize_checkpoint, run_crush,
    run_crush_mmap, AllocPrecision, CrushConfig, CrushResult, MixedPrecisionPlan,
    TensorBudgetProfile, INT4_BLOCK_SIZE, INT4_SHAPES_METADATA_KEY, KEEP_FP16_METADATA_KEY,
};
use crushml::quantize::{
    active_simd_backend, cosine_similarity, dequantize_f8_e4m3, dequantize_f8_e5m2,
    dequantize_fp16_bytes, dequantize_int4_packed, dequantize_int4_salience, dequantize_int8,
    quantize_f8_e4m3, quantize_f8_e5m2, quantize_fp16_bytes, quantize_int4_packed,
    quantize_int4_salience, quantize_int8_symmetric, rmse, sqnr_db,
};
use crushml::safetensors::{
    read_safetensors, read_safetensors_with_metadata, write_safetensors, CheckpointReader, DType,
    SafetensorsReader, TensorData,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        // Parallel diff tests can start on the same clock tick.
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("{prefix}_{}_{id}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("could not create {}: {e}", dir.display()),
            }
        }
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
fn test_sqnr_and_rmse_known_reconstruction_errors() {
    let a = [3.0, 4.0];
    let b = [2.0, 2.0];
    assert!((sqnr_db(&a, &b).unwrap() - 10.0 * 5.0_f64.log10()).abs() < 1e-12);
    assert!((rmse(&a, &b).unwrap() - 2.5_f64.sqrt()).abs() < 1e-12);

    // Cosine stays perfect when values are uniformly scaled, but the new metrics
    // expose that error, including when noise energy exceeds signal energy.
    let a = [1.0, 2.0];
    let b = [3.0, 6.0];
    assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-12);
    assert!((sqnr_db(&a, &b).unwrap() - 10.0 * 0.25_f64.log10()).abs() < 1e-12);
    assert!((rmse(&a, &b).unwrap() - 10.0_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn test_sqnr_and_rmse_edge_cases() {
    assert_eq!(sqnr_db(&[1.0], &[1.0]), None);
    assert_eq!(rmse(&[1.0], &[1.0]), Some(0.0));
    assert_eq!(sqnr_db(&[0.0], &[0.0]), None);
    assert_eq!(rmse(&[0.0], &[0.0]), Some(0.0));
    assert_eq!(sqnr_db(&[0.0], &[2.0]), None);
    assert_eq!(rmse(&[0.0], &[2.0]), Some(2.0));

    assert_eq!(sqnr_db(&[], &[]), None);
    assert_eq!(rmse(&[], &[]), None);
    assert_eq!(sqnr_db(&[1.0, 2.0], &[1.0]), None);
    assert_eq!(rmse(&[1.0, 2.0], &[1.0]), None);
    for (x, y) in [
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
        (1.0, f32::NEG_INFINITY),
    ] {
        assert_eq!(sqnr_db(&[x], &[y]), None);
        assert_eq!(rmse(&[x], &[y]), None);
    }

    // Accumulating in f64 avoids overflow at f32::MAX and underflow for subnormals.
    let max = f32::MAX;
    assert_eq!(rmse(&[max], &[-max]), Some(2.0 * max as f64));
    assert!((sqnr_db(&[max], &[-max]).unwrap() - 10.0 * 0.25_f64.log10()).abs() < 1e-12);
    let tiny = f32::from_bits(1);
    assert_eq!(sqnr_db(&[tiny], &[0.0]), Some(0.0));
    assert_eq!(rmse(&[tiny], &[0.0]), Some(tiny as f64));
}

#[test]
fn test_run_aggregates_fidelity_over_float_elements_not_tensors() {
    let dir = TempDir::new("crushml_fidelity");
    let model = dir.path().join("model.safetensors");
    // Exactly halfway between FP16 values: rounds to 1.0 and 2.0, respectively.
    let a = 1.0_f32 + 1.0 / 2048.0;
    let b = 2.0_f32 + 1.0 / 1024.0;
    write_safetensors(
        &model,
        &[
            TensorData::from_f32("a", vec![1], &[a]),
            TensorData::from_f32("b", vec![3], &[b, -1.0, 0.0]),
            TensorData {
                name: "flags".into(),
                dtype: DType::BOOL,
                shape: vec![4],
                raw: vec![1, 0, 0, 1],
            },
        ],
        None,
    )
    .unwrap();

    let result = run_crush(&CrushConfig {
        model_path: Some(model),
        output_dir: dir.path().join("out"),
        ..Default::default()
    })
    .unwrap();
    let fp16 = result
        .variants
        .iter()
        .find(|v| v.variant == "fp16")
        .unwrap();
    let signal = (a as f64).powi(2) + (b as f64).powi(2) + 1.0;
    let noise = (a as f64 - 1.0).powi(2) + (b as f64 - 2.0).powi(2);
    assert!((fp16.sqnr_db.unwrap() - 10.0 * (signal / noise).log10()).abs() < 1e-12);
    assert!((fp16.rmse.unwrap() - (noise / 4.0).sqrt()).abs() < 1e-12);
    let baseline = &result.variants[0];
    assert_eq!(baseline.sqnr_db, None);
    assert_eq!(baseline.rmse, Some(0.0));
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
fn quiet_run_suppresses_the_summary_but_keeps_json_and_errors() {
    for flag in ["--quiet", "-q"] {
        let dir = TempDir::new("quiet_run");
        let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .args(["run", "--demo", flag, "--no-browser", "--output"])
            .arg(dir.path())
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output.stderr);
        assert!(output.stdout.is_empty());
        assert!(fs::read_dir(dir.path()).unwrap().next().is_some());
    }

    let dir = TempDir::new("quiet_json");
    let json = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "-q", "--json", "--output"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(json.status.success());
    let result: CrushResult = serde_json::from_slice(&json.stdout).unwrap();
    assert!(result.tensor_count > 0);

    let error = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--quiet"])
        .output()
        .unwrap();
    assert!(!error.status.success());
    assert!(error.stdout.is_empty());
    assert!(String::from_utf8_lossy(&error.stderr).contains("Error:"));
}

#[test]
fn run_summary_shows_quality_metrics_from_the_saved_report() {
    let dir = TempDir::new("summary_metrics");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "--output"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    let header = text
        .lines()
        .find(|line| line.starts_with("Variant"))
        .unwrap();
    assert!(header.contains("SQNR (dB)"));
    assert!(header.contains("RMSE"));

    let run = fs::read_dir(dir.path())
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let report: CrushResult =
        serde_json::from_slice(&fs::read(run.join("results.json")).unwrap()).unwrap();
    assert!(report.variants.iter().any(|v| v.sqnr_db.is_none()));
    assert!(report.variants.iter().any(|v| v.sqnr_db.is_some()));
    for v in report.variants {
        let row = text
            .lines()
            .find(|line| {
                line.trim_start()
                    .trim_start_matches('*')
                    .split_whitespace()
                    .next()
                    == Some(v.variant.as_str())
            })
            .unwrap();
        let cells: Vec<_> = row.split_whitespace().rev().collect();
        assert_eq!(
            cells[3],
            v.sqnr_db
                .map_or_else(|| "N/A".to_string(), |n| format!("{n:.2}"))
        );
        assert_eq!(
            cells[2],
            v.rmse
                .map_or_else(|| "N/A".to_string(), |n| format!("{n:.6}"))
        );
    }
}

#[test]
fn test_cli_demo_json_stdout() {
    let dir = TempDir::new("crushml_cli_demo");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "--json", "--output"])
        .arg(dir.path())
        .output()
        .expect("run crushml CLI");

    assert_eq!(
        output.status.code(),
        Some(0),
        "CLI stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: CrushResult =
        serde_json::from_slice(&output.stdout).expect("stdout must contain only a JSON result");
    assert!(result.tensor_count > 0);
    assert_eq!(result.variants.len(), 5);
    assert!(Path::new(&result.best_artifact_path).is_file());

    let results_path = Path::new(&result.results_path);
    let expected_dir = {
        let p = fs::canonicalize(dir.path()).expect("canonicalize output dir");
        #[cfg(windows)]
        {
            let s = p.to_string_lossy();
            if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
                PathBuf::from(format!(r"\\{rest}"))
            } else if let Some(rest) = s.strip_prefix(r"\\?\") {
                PathBuf::from(rest)
            } else {
                p
            }
        }
        #[cfg(not(windows))]
        {
            p
        }
    };
    assert!(results_path.starts_with(&expected_dir));
    let saved_result: serde_json::Value =
        serde_json::from_slice(&fs::read(results_path).expect("read results.json"))
            .expect("parse results.json");
    let stdout_result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(stdout_result, saved_result);
    let variants = saved_result["variants"].as_array().unwrap();
    assert!(variants[0].get("sqnr_db").unwrap().is_null());
    assert_eq!(variants[0]["rmse"], 0.0);
    for variant in &variants[1..] {
        assert!(variant["sqnr_db"].as_f64().unwrap().is_finite());
        assert!(variant["rmse"].as_f64().unwrap() > 0.0);
    }

    let report = fs::read_to_string(&result.report_path).expect("read report.md");
    assert!(report.contains("| Cosine Sim | SQNR (dB) | RMSE | Max Diff |"));
    for (variant, row) in result
        .variants
        .iter()
        .zip(report.lines().filter(|line| line.starts_with("| `")))
    {
        let cells: Vec<_> = row.trim_matches('|').split('|').map(str::trim).collect();
        assert_eq!(cells[0], format!("`{}`", variant.variant));
        assert_eq!(
            cells[5],
            variant
                .sqnr_db
                .map_or_else(|| "N/A".into(), |v| format!("{v:.2}"))
        );
        assert_eq!(cells[6], format!("{:.6e}", variant.rmse.unwrap()));
    }
    let variant_section = report
        .split("## DType Breakdown")
        .next()
        .expect("variant table precedes DType Breakdown");
    assert_eq!(
        variant_section
            .lines()
            .filter(|line| line.starts_with("| `"))
            .count(),
        5
    );
}

fn run_demo(output_dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "--output"])
        .arg(output_dir)
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn test_cli_run_min_sqnr_sets_exit_code() {
    let dir = TempDir::new("min_sqnr");
    let first = run_demo(dir.path(), &["--json"]);
    assert_eq!(first.status.code(), Some(0));
    let result: CrushResult = serde_json::from_slice(&first.stdout).unwrap();
    let sqnr = result
        .variants
        .iter()
        .find(|v| v.variant == result.recommended_variant)
        .and_then(|v| v.sqnr_db)
        .expect("the demo recommends a variant with a finite SQNR");

    for limit in [sqnr - 1.0, -20.0] {
        let pass = run_demo(dir.path(), &["--min-sqnr", &limit.to_string()]);
        assert_eq!(pass.status.code(), Some(0), "{limit}");
        assert!(pass.stderr.is_empty(), "{limit}");
    }

    let limit = (sqnr + 1.0).to_string();
    let fail = run_demo(dir.path(), &["--min-sqnr", &limit]);
    assert_eq!(fail.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&fail.stdout).contains("Recommended:"));
    let stderr = String::from_utf8_lossy(&fail.stderr);
    for part in [&result.recommended_variant, &sqnr.to_string(), &limit] {
        assert!(stderr.contains(part.as_str()), "{stderr}");
    }

    // --json still puts the whole report on stdout, and the files are written.
    let fail = run_demo(dir.path(), &["--json", "--min-sqnr", &limit]);
    assert_eq!(fail.status.code(), Some(1));
    let report: CrushResult = serde_json::from_slice(&fail.stdout).unwrap();
    assert!(Path::new(&report.results_path).is_file());
    assert!(Path::new(&report.report_path).is_file());
    assert!(Path::new(&report.best_artifact_path).is_file());

    // --quiet hides the table but not the failure.
    let fail = run_demo(dir.path(), &["--quiet", "--min-sqnr", &limit]);
    assert_eq!(fail.status.code(), Some(1));
    assert!(fail.stdout.is_empty());
    assert!(String::from_utf8_lossy(&fail.stderr).contains("--min-sqnr"));
}

#[test]
fn test_cli_run_min_sqnr_rejects_bad_values_and_modes() {
    let dir = TempDir::new("min_sqnr_invalid");
    let output_dir = dir.path().join("out");
    let cases: [&[&str]; 6] = [
        &["--min-sqnr", "NaN"],
        &["--min-sqnr", "inf"],
        &["--min-sqnr", "-inf"],
        &["--min-sqnr", "oops"],
        &["--min-sqnr", "30", "--ui", "--no-browser"],
        &["--min-sqnr", "30", "--format", "gguf"],
    ];
    for args in cases {
        let output = run_demo(&output_dir, args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("--min-sqnr"),
            "{args:?}"
        );
        assert!(!output_dir.exists(), "{args:?}");
    }
}

#[test]
fn test_cli_run_threads_json() {
    for (flag, count) in [("--threads", "1"), ("-j", "3")] {
        let dir = TempDir::new("crushml_cli_threads");
        let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .args(["run", "--demo", "--json", flag, count, "--output"])
            .arg(dir.path())
            .env("RAYON_NUM_THREADS", "2")
            .output()
            .expect("run crushml CLI");
        assert!(
            output.status.success(),
            "CLI stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("stdout must contain only JSON");
        assert_eq!(result["rayon_threads"], count.parse::<usize>().unwrap());
        assert_eq!(result["variants"].as_array().unwrap().len(), 5);
        let saved: serde_json::Value =
            serde_json::from_slice(&fs::read(result["results_path"].as_str().unwrap()).unwrap())
                .expect("parse results.json");
        assert_eq!(result, saved);
    }
}

#[test]
fn test_cli_run_default_threads_respects_environment() {
    let dir = TempDir::new("crushml_cli_threads_default");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "--json", "--output"])
        .arg(dir.path())
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("run crushml CLI");
    assert!(
        output.status.success(),
        "CLI stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["rayon_threads"], 2);
}

#[test]
fn test_run_result_preserves_legacy_reports_and_scoped_pool() {
    let dir = TempDir::new("crushml_scoped_pool");
    let cfg = CrushConfig {
        output_dir: dir.path().to_path_buf(),
        demo: true,
        ..Default::default()
    };
    let global_threads = rayon::current_num_threads();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let result = pool.install(|| run_crush(&cfg)).unwrap();
    assert_eq!(result.rayon_threads, Some(1));
    assert_eq!(rayon::current_num_threads(), global_threads);

    let mut old_report = serde_json::to_value(result).unwrap();
    old_report.as_object_mut().unwrap().remove("rayon_threads");
    for variant in old_report["variants"].as_array_mut().unwrap() {
        let variant = variant.as_object_mut().unwrap();
        variant.remove("sqnr_db");
        variant.remove("rmse");
        assert!(variant.remove("sha256").unwrap().is_string());
    }
    let parsed: CrushResult = serde_json::from_value(old_report).unwrap();
    assert_eq!(parsed.rayon_threads, None);
    assert!(parsed
        .variants
        .iter()
        .all(|v| v.sqnr_db.is_none() && v.rmse.is_none() && v.sha256.is_none()));
}

#[test]
fn results_json_records_the_digest_of_every_written_artifact() {
    let dir = TempDir::new("crushml_digests");
    let result = run_crush(&CrushConfig {
        output_dir: dir.path().to_path_buf(),
        demo: true,
        ..Default::default()
    })
    .unwrap();
    let saved: CrushResult =
        serde_json::from_slice(&fs::read(&result.results_path).unwrap()).unwrap();

    let mut digests = std::collections::BTreeSet::new();
    for variant in &saved.variants {
        let mut hasher = crushml::sha256::Sha256::new();
        hasher.update(&fs::read(&variant.artifact).unwrap());
        let digest = hasher.finish_hex();
        assert_eq!(
            variant.sha256.as_ref(),
            Some(&digest),
            "{}",
            variant.variant
        );
        digests.insert(digest);
    }
    assert_eq!(digests.len(), 5, "every variant has its own contents");
}

#[test]
fn test_cli_run_threads_text_summary() {
    let dir = TempDir::new("crushml_cli_threads_text");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "-j", "1", "--output"])
        .arg(dir.path())
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("run crushml CLI");
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("Rayon threads: 1"));
}

#[test]
fn test_cli_run_threads_rejects_zero() {
    let dir = TempDir::new("crushml_cli_threads_invalid");
    for flag in ["--threads", "-j"] {
        let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .args(["run", "--demo", flag, "0", "--output"])
            .arg(dir.path())
            .output()
            .expect("run crushml CLI with zero threads");
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("at least 1"));
        assert!(output.stdout.is_empty());
        assert!(fs::read_dir(dir.path()).unwrap().next().is_none());
    }
}

#[test]
fn test_cli_gguf_rejects_threads() {
    let dir = TempDir::new("crushml_gguf_threads_invalid");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args([
            "run",
            "--demo",
            "--format",
            "gguf",
            "--threads",
            "1",
            "--output",
        ])
        .arg(dir.path())
        .output()
        .expect("run GGUF export with unsupported thread flag");
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("--threads is only supported for the safetensors sweep"));
    assert!(output.stdout.is_empty());
    assert!(fs::read_dir(dir.path()).unwrap().next().is_none());
}

#[test]
fn test_cli_info_text() {
    let dir = TempDir::new("crushml_cli_info");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("info")
        .env("RAYON_NUM_THREADS", "2")
        .current_dir(dir.path())
        .output()
        .expect("run crushml info");

    assert!(
        output.status.success(),
        "CLI stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        stdout.lines().collect::<Vec<_>>(),
        [
            format!("crushml {}", env!("CARGO_PKG_VERSION")),
            format!("OS: {}", std::env::consts::OS),
            format!("Architecture: {}", std::env::consts::ARCH),
            "Rayon threads: 2".to_owned(),
        ]
    );
    assert!(fs::read_dir(dir.path()).unwrap().next().is_none());
}

#[test]
fn test_cli_info_json() {
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["info", "--json"])
        .env("RAYON_NUM_THREADS", "3")
        .output()
        .expect("run crushml info as JSON");

    assert!(
        output.status.success(),
        "CLI stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    let info: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("stdout must contain only JSON");
    assert_eq!(
        info,
        serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "rayon_threads": 3,
        })
    );
}

#[test]
fn test_cli_doctor_text_is_read_only() {
    let dir = TempDir::new("crushml_cli_doctor");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("doctor")
        .env("RAYON_NUM_THREADS", "2")
        .current_dir(dir.path())
        .output()
        .expect("run crushml doctor");

    assert!(
        output.status.success(),
        "CLI stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&format!("OS: {}", std::env::consts::OS)));
    assert!(stdout.contains(&format!("Architecture: {}", std::env::consts::ARCH)));
    assert!(stdout.contains(&format!("SIMD backend: {}", active_simd_backend())));
    assert!(stdout.contains("Rayon threads: 2"));
    assert!(stdout.contains("Loopback HTTP bind: OK"));
    assert!(fs::read_dir(dir.path()).unwrap().next().is_none());
}

#[test]
fn test_cli_doctor_json() {
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["doctor", "--json"])
        .env("RAYON_NUM_THREADS", "3")
        .output()
        .expect("run crushml doctor as JSON");

    assert!(
        output.status.success(),
        "CLI stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    let info: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("stdout must contain only JSON");
    assert_eq!(
        info,
        serde_json::json!({
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "simd_backend": active_simd_backend(),
            "rayon_threads": 3,
            "loopback_bind": true,
            "loopback_bind_error": null,
        })
    );
}

#[test]
fn test_cli_version_still_prints_only_version() {
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("--version")
        .output()
        .expect("run crushml --version");
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap().trim_end(),
        concat!("crushml ", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn test_cli_missing_input_exits_nonzero() {
    let dir = TempDir::new("crushml_cli_missing_input");
    let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--json", "--output"])
        .arg(dir.path())
        .output()
        .expect("run crushml CLI without input");

    assert!(
        output.status.code().is_some_and(|code| code != 0),
        "expected a nonzero exit code, got {}",
        output.status
    );
    assert!(output.stdout.is_empty(), "unexpected stdout on error");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--demo"),
        "expected missing-input diagnostic, got {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(fs::read_dir(dir.path()).unwrap().next().is_none());
}

fn run_diff_args(baseline: &[TensorData], candidate: &[TensorData], args: &[&str]) -> Output {
    let dir = TempDir::new("crushml_diff");
    let a = dir.path().join("baseline.safetensors");
    let b = dir.path().join("candidate.safetensors");
    write_safetensors(&a, baseline, None).unwrap();
    write_safetensors(&b, candidate, None).unwrap();
    Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("diff")
        .arg(a)
        .arg(b)
        .args(args)
        .output()
        .unwrap()
}

fn run_diff(baseline: &[TensorData], candidate: &[TensorData], json: bool) -> Output {
    let args: &[&str] = if json { &["--json"] } else { &[] };
    let output = run_diff_args(baseline, candidate, args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn diff_only_changed_filters_both_formats_without_changing_rows() {
    let ids = TensorData {
        name: "retyped".into(),
        dtype: DType::I8,
        shape: vec![1],
        raw: vec![1],
    };
    let baseline = [
        TensorData::from_f32("stable", vec![1], &[1.0]),
        TensorData::from_f32("modified", vec![1], &[2.0]),
        TensorData::from_f32("removed", vec![1], &[3.0]),
        ids.clone(),
    ];
    let candidate = [
        baseline[0].clone(),
        TensorData::from_f32("modified", vec![1], &[4.0]),
        TensorData::from_f32("added", vec![1], &[5.0]),
        TensorData {
            dtype: DType::U8,
            ..ids
        },
    ];

    let text = run_diff_args(&baseline, &candidate, &["--only-changed"]);
    assert!(text.status.success(), "{:?}", text.stderr);
    let table = String::from_utf8(text.stdout).unwrap();
    assert!(!table.contains("stable"));
    for name in ["modified", "removed", "added", "retyped"] {
        assert!(table.contains(name), "{table}");
    }

    let full = run_diff(&baseline, &candidate, true);
    let mut expected: Vec<serde_json::Value> = serde_json::from_slice(&full.stdout).unwrap();
    assert_eq!(expected.len(), 5);
    expected.retain(|row| row["name"] != "stable");
    let filtered = run_diff_args(&baseline, &candidate, &["--only-changed", "--json"]);
    assert!(filtered.status.success());
    let actual: Vec<serde_json::Value> = serde_json::from_slice(&filtered.stdout).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn diff_summary_only_identical_zero_reports_undefined_cosine() {
    let tensors = [TensorData::from_f32("zero_weights", vec![1], &[0.0])];
    let output = run_diff_args(&tensors, &tensors, &["--summary-only", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        summary,
        serde_json::json!({
            "total": 1, "matched": 1, "identical": 1, "changed": 0,
            "missing_in_baseline": 0, "missing_in_candidate": 0, "dtype_changed": 0,
            "worst_cosine": null, "max_abs_diff": 0.0
        })
    );
    let text = run_diff_args(&tensors, &tensors, &["--summary-only"]);
    assert!(text.status.success());
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains("Worst cosine: N/A"));
    assert!(!text.contains("zero_weights"));
}

#[test]
fn diff_summary_only_counts_full_diff_and_preserves_checks() {
    let weight = |name, value| TensorData::from_f32(name, vec![1], &[value]);
    let baseline = [
        weight("unchanged_weight", 1.0),
        weight("inverted_weight", 2.0),
        weight("retyped_weight", 1.0),
        weight("old_weight", 0.0),
        weight("nonfinite_weight", f32::NAN),
    ];
    let candidate = [
        baseline[0].clone(),
        weight("inverted_weight", -3.0),
        TensorData {
            name: "retyped_weight".into(),
            dtype: DType::U8,
            shape: vec![1],
            raw: vec![1],
        },
        weight("new_weight", 0.0),
        baseline[4].clone(),
    ];

    let output = run_diff_args(
        &baseline,
        &candidate,
        &["--summary-only", "--json", "--only-changed", "--strict"],
    );
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("old_weight"));
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        summary,
        serde_json::json!({
            "total": 6, "matched": 4, "identical": 1, "changed": 3,
            "missing_in_baseline": 1, "missing_in_candidate": 1, "dtype_changed": 1,
            "worst_cosine": -1.0, "max_abs_diff": 5.0
        })
    );

    let output = run_diff_args(&baseline, &candidate, &["--summary-only"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    for field in [
        "Total: 6",
        "Matched: 4",
        "Identical: 1",
        "Changed: 3",
        "Missing in baseline: 1",
        "Missing in candidate: 1",
        "Dtype changed: 1",
        "Worst cosine: -1",
        "Max abs diff: 5",
    ] {
        assert!(text.lines().any(|line| line.starts_with(field)), "{text}");
    }
    assert!(!text.contains("_weight"));
}

#[test]
fn diff_only_changed_does_not_bypass_metric_checks() {
    let zero = [TensorData::from_f32("zero", vec![1], &[0.0])];
    let output = run_diff_args(
        &zero,
        &zero,
        &["--only-changed", "--json", "--min-cosine", "0"],
    );
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(String::from_utf8(output.stdout).unwrap().trim(), "[]");
    assert!(String::from_utf8_lossy(&output.stderr).contains("zero"));
}

#[test]
fn test_diff_thresholds_preserve_output_and_enforce_inclusive_limits() {
    let baseline = [
        TensorData::from_f32("drifted", vec![2], &[1.0, 0.0]),
        TensorData::from_f32("unchanged", vec![1], &[1.0]),
    ];
    let candidate = [
        TensorData::from_f32("drifted", vec![2], &[0.0, 1.0]),
        baseline[1].clone(),
    ];

    for format in [vec![], vec!["--json"]] {
        let plain = run_diff_args(&baseline, &candidate, &format);
        assert!(plain.status.success());
        assert!(plain.stderr.is_empty());
        let with = |limits: &[&str]| {
            let mut args = format.clone();
            args.extend_from_slice(limits);
            run_diff_args(&baseline, &candidate, &args)
        };
        let pass = with(&["--min-cosine", "0", "--max-abs", "1", "--strict"]);
        assert!(pass.status.success(), "{:?}", pass.stderr);
        assert_eq!(pass.stdout, plain.stdout);
        assert!(pass.stderr.is_empty());

        for (limits, expected) in [
            (vec!["--min-cosine", "0.1"], vec!["--min-cosine"]),
            (vec!["--max-abs", "0.9"], vec!["--max-abs"]),
            (
                vec!["--min-cosine", "0.1", "--max-abs", "0.9"],
                vec!["--min-cosine", "--max-abs"],
            ),
        ] {
            let fail = with(&limits);
            assert_eq!(fail.status.code(), Some(1));
            assert_eq!(fail.stdout, plain.stdout);
            let stderr = String::from_utf8_lossy(&fail.stderr);
            assert!(stderr.contains("drifted"), "{stderr}");
            assert!(!stderr.contains("unchanged"), "{stderr}");
            for flag in expected {
                assert!(stderr.contains(flag), "{stderr}");
            }
        }
    }

    let baseline = [TensorData::from_f32("opposite", vec![1], &[1.0])];
    let candidate = [TensorData::from_f32("opposite", vec![1], &[-1.0])];
    let pass = run_diff_args(
        &baseline,
        &candidate,
        &["--min-cosine", "-1", "--max-abs", "2"],
    );
    assert!(pass.status.success(), "{:?}", pass.stderr);
    let fail = run_diff_args(&baseline, &candidate, &["--min-cosine", "-0.9"]);
    assert_eq!(fail.status.code(), Some(1));
}

#[test]
fn test_diff_strict_rejects_missing_and_shape_mismatched_tensors() {
    let baseline = [
        TensorData::from_f32("removed", vec![1], &[1.0]),
        TensorData::from_f32("reshaped", vec![1, 2], &[1.0, 2.0]),
        TensorData::from_f32("weight", vec![1], &[1.0]),
    ];
    let candidate = [
        TensorData::from_f32("added", vec![1], &[1.0]),
        TensorData::from_f32("reshaped", vec![2], &[1.0, 2.0]),
        baseline[2].clone(),
    ];
    let plain = run_diff_args(&baseline, &candidate, &["--json"]);
    let pass = run_diff_args(
        &baseline,
        &candidate,
        &["--json", "--min-cosine", "1", "--max-abs", "0"],
    );
    assert!(pass.status.success(), "{:?}", pass.stderr);
    assert_eq!(pass.stdout, plain.stdout);
    assert!(pass.stderr.is_empty());

    let fail = run_diff_args(&baseline, &candidate, &["--json", "--strict"]);
    assert_eq!(fail.status.code(), Some(1));
    assert_eq!(fail.stdout, plain.stdout);
    let stderr = String::from_utf8_lossy(&fail.stderr);
    for message in [
        "--strict",
        "added",
        "missing_in_baseline",
        "removed",
        "missing_in_candidate",
        "reshaped",
        "shape mismatch",
    ] {
        assert!(stderr.contains(message), "{stderr}");
    }
    assert!(!stderr.contains("weight"), "{stderr}");
}

#[test]
fn test_diff_thresholds_reject_unavailable_requested_metrics() {
    let zero = [TensorData::from_f32("zero", vec![1], &[0.0])];
    let pass = run_diff_args(&zero, &zero, &["--json", "--max-abs", "0"]);
    assert!(pass.status.success(), "{:?}", pass.stderr);
    let fail = run_diff_args(&zero, &zero, &["--json", "--min-cosine", "0"]);
    assert_eq!(fail.status.code(), Some(1));
    assert_eq!(fail.stdout, pass.stdout);
    let stderr = String::from_utf8_lossy(&fail.stderr);
    assert!(
        stderr.contains("zero norm") && stderr.contains("--min-cosine"),
        "{stderr}"
    );

    let tensors = [
        TensorData::from_f32("nan", vec![1], &[f32::NAN]),
        TensorData::from_f32("empty", vec![0], &[]),
        TensorData {
            name: "ids".into(),
            dtype: DType::I64,
            shape: vec![1],
            raw: 1_i64.to_le_bytes().to_vec(),
        },
    ];
    let mut candidate = tensors.clone();
    candidate[2] = TensorData::from_f32("ids", vec![1], &[1.0]);
    let plain = run_diff_args(&tensors, &candidate, &["--json"]);
    assert!(plain.status.success());
    let fail = run_diff_args(&tensors, &candidate, &["--json", "--max-abs", "1"]);
    assert_eq!(fail.status.code(), Some(1));
    assert_eq!(fail.stdout, plain.stdout);
    let stderr = String::from_utf8_lossy(&fail.stderr);
    for reason in [
        "non-finite values",
        "empty tensor",
        "unsupported baseline dtype",
        "--max-abs",
    ] {
        assert!(stderr.contains(reason), "{stderr}");
    }
}

#[test]
fn test_diff_thresholds_for_non_float_metrics() {
    let ids = |value: i64| TensorData {
        name: "ids".into(),
        dtype: DType::I64,
        shape: vec![1],
        raw: value.to_le_bytes().to_vec(),
    };
    let baseline = [ids(7)];
    let candidate = [ids(9)];
    let plain = run_diff_args(&baseline, &candidate, &["--json"]);
    assert!(plain.status.success());
    let rows: serde_json::Value = serde_json::from_slice(&plain.stdout).unwrap();
    assert_eq!(rows[0]["exact_match"], false);
    assert_eq!(rows[0]["max_abs_diff"], 2.0);
    assert!(rows[0]["cosine_similarity"].is_null());
    let pass = run_diff_args(&baseline, &candidate, &["--json", "--max-abs", "2"]);
    assert!(pass.status.success(), "{:?}", pass.stderr);
    assert_eq!(pass.stdout, plain.stdout);
    let fail = run_diff_args(&baseline, &candidate, &["--json", "--max-abs", "1"]);
    assert_eq!(fail.status.code(), Some(1));
    assert_eq!(fail.stdout, plain.stdout);
    assert!(String::from_utf8_lossy(&fail.stderr).contains("exceeds --max-abs"));

    let fail = run_diff_args(&baseline, &candidate, &["--json", "--min-cosine", "-1"]);
    assert_eq!(fail.status.code(), Some(1));
    assert_eq!(fail.stdout, plain.stdout);
    assert!(String::from_utf8_lossy(&fail.stderr).contains("cannot evaluate --min-cosine"));

    // BOOL supports exact_match but neither numeric threshold metric.
    let flag = [TensorData {
        name: "flag".into(),
        dtype: DType::BOOL,
        shape: vec![1],
        raw: vec![1],
    }];
    let plain = run_diff_args(&flag, &flag, &["--json"]);
    assert!(plain.status.success());
    let fail = run_diff_args(&flag, &flag, &["--json", "--max-abs", "0"]);
    assert_eq!(fail.status.code(), Some(1));
    assert_eq!(fail.stdout, plain.stdout);
    assert!(String::from_utf8_lossy(&fail.stderr).contains("cannot evaluate --max-abs"));
}

#[test]
fn test_diff_thresholds_reject_invalid_limits_before_reading_checkpoints() {
    for (flag, values) in [
        (
            "--min-cosine",
            &["NaN", "inf", "-inf", "1.1", "-1.1", "oops"][..],
        ),
        ("--max-abs", &["NaN", "inf", "-inf", "-0.1", "oops"][..]),
    ] {
        for value in values {
            let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
                .args(["diff", "missing-a.safetensors", "missing-b.safetensors"])
                .arg(format!("{flag}={value}"))
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2), "{flag}={value}");
            assert!(output.stdout.is_empty());
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(flag) && stderr.contains("finite"),
                "{stderr}"
            );
            assert!(!stderr.contains("Baseline:"), "{stderr}");
        }
    }
}

#[test]
fn test_diff_reports_name_union_dtype_and_metrics() {
    let baseline = [
        TensorData::from_f32("weight", vec![2], &[1.0, 0.0]),
        TensorData::from_f32("removed", vec![2], &[1.0, 2.0]),
    ];
    let candidate = [
        TensorData::from_f32("added", vec![], &[5.0]),
        TensorData {
            name: "weight".into(),
            dtype: DType::F16,
            shape: vec![2],
            raw: quantize_fp16_bytes(&[3.0, 4.0]),
        },
    ];
    let output = run_diff(&baseline, &candidate, true);
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["name"], "added");
    assert_eq!(rows[0]["status"], "missing_in_baseline");
    assert_eq!(rows[0]["size_delta_bytes"], 4);
    assert_eq!(rows[1]["name"], "removed");
    assert_eq!(rows[1]["status"], "missing_in_candidate");
    assert_eq!(rows[1]["size_delta_bytes"], -8);
    for row in &rows[..2] {
        assert!(row["cosine_similarity"].is_null());
        assert!(row["max_abs_diff"].is_null());
    }
    let weight = &rows[2];
    assert_eq!(weight["name"], "weight");
    assert_eq!(weight["status"], "matched");
    assert_eq!(weight["baseline_dtype"], "F32");
    assert_eq!(weight["candidate_dtype"], "F16");
    assert_eq!(weight["dtype_changed"], true);
    assert_eq!(weight["size_delta_bytes"], -4);
    assert!((weight["cosine_similarity"].as_f64().unwrap() - 0.6).abs() < 1e-12);
    assert_eq!(weight["max_abs_diff"], 4.0);
}

#[test]
fn test_diff_marks_incomparable_tensors_and_keeps_comparing() {
    let baseline = [
        TensorData::from_f32("ids", vec![1], &[1.0]),
        TensorData::from_f32("reshaped", vec![1, 2], &[1.0, 2.0]),
        TensorData::from_f32("tiny", vec![1], &[1e-20]),
    ];
    let candidate = [
        TensorData {
            name: "ids".into(),
            dtype: DType::I64,
            shape: vec![1],
            raw: 1_i64.to_le_bytes().to_vec(),
        },
        TensorData::from_f32("reshaped", vec![2], &[1.0, 2.0]),
        baseline[2].clone(),
    ];
    let output = run_diff(&baseline, &candidate, true);
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout).unwrap();
    for row in &rows[..2] {
        assert_eq!(row["status"], "matched");
        assert!(row["cosine_similarity"].is_null());
        assert!(row["max_abs_diff"].is_null());
    }
    assert_eq!(rows[0]["reason"], "unsupported candidate dtype");
    assert_eq!(rows[1]["reason"], "shape mismatch");
    assert_eq!(rows[2]["cosine_similarity"], 1.0);
    assert_eq!(rows[2]["max_abs_diff"], 0.0);

    let output = run_diff(&baseline, &candidate, false);
    let table = String::from_utf8(output.stdout).unwrap();
    let ids = table.lines().find(|line| line.contains("ids")).unwrap();
    assert!(ids.contains("F32 -> I64"));
    assert!(ids.contains("unsupported candidate dtype"));
    assert_eq!(ids.matches("N/A").count(), 4);
    assert!(table.contains("shape mismatch"));
    assert!(table.contains("1.000000"));
}

#[test]
fn test_diff_distinguishes_undefined_metrics_from_zero() {
    let tensors = [
        TensorData::from_f32("empty", vec![0], &[]),
        TensorData::from_f32("nan", vec![1], &[f32::NAN]),
        TensorData::from_f32("zero", vec![1], &[0.0]),
    ];
    let output = run_diff(&tensors, &tensors, true);
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout).unwrap();
    for row in &rows {
        assert_eq!(row["dtype_changed"], false);
        assert!(row["cosine_similarity"].is_null());
        assert!(row["reason"].is_string());
    }
    for row in &rows[..2] {
        assert!(row["max_abs_diff"].is_null());
    }
    assert_eq!(rows[2]["max_abs_diff"], 0.0);

    let mut partial = TensorData::from_f32("partial", vec![1], &[1.0]);
    partial.raw.push(0);
    let short = TensorData::from_f32("short", vec![2], &[1.0]);
    let dir = TempDir::new("crushml_diff_bad_len");
    for (name, bad) in [("partial", partial), ("short", short)] {
        let path = dir.path().join(format!("{name}.safetensors"));
        write_safetensors(&path, &[bad], None).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .arg("diff")
            .arg(&path)
            .arg(&path)
            .output()
            .unwrap();
        assert!(!output.status.success(), "expected failure for {name}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("Shape byte count mismatch"),
            "unexpected stderr for {name}: {stderr}"
        );
    }
}

#[test]
fn test_diff_reports_sqnr_and_rmse() {
    let ids = |value: i64| TensorData {
        name: "e_ids".into(),
        dtype: DType::I64,
        shape: vec![1],
        raw: value.to_le_bytes().to_vec(),
    };
    let baseline = [
        TensorData::from_f32("a_same", vec![2], &[3.0, 4.0]),
        TensorData::from_f32("b_changed", vec![2], &[3.0, 4.0]),
        TensorData::from_f32("c_zero_baseline", vec![2], &[0.0, 0.0]),
        TensorData::from_f32("d_zero_candidate", vec![2], &[3.0, 4.0]),
        ids(1),
        TensorData::from_f32("f_removed", vec![1], &[1.0]),
    ];
    let candidate = [
        baseline[0].clone(),
        TensorData::from_f32("b_changed", vec![2], &[3.0, 4.5]),
        TensorData::from_f32("c_zero_baseline", vec![2], &[3.0, 4.0]),
        TensorData::from_f32("d_zero_candidate", vec![2], &[0.0, 0.0]),
        ids(2),
    ];

    let output = run_diff(&baseline, &candidate, true);
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout).unwrap();
    // Signal energy is 25. The changed tensor has an error energy of 0.25.
    let expected = [
        (None, Some(0.0)),
        (Some(20.0), Some(0.125_f64.sqrt())),
        (None, Some(12.5_f64.sqrt())),
        (Some(0.0), Some(12.5_f64.sqrt())),
        (None, None),
        (None, None),
    ];
    assert_eq!(rows.len(), expected.len());
    for (row, (sqnr, rmse)) in rows.iter().zip(expected) {
        for (field, value) in [("sqnr_db", sqnr), ("rmse", rmse)] {
            match value {
                Some(value) => {
                    let actual = row[field].as_f64().unwrap();
                    assert!((actual - value).abs() < 1e-9, "{field}: {row}");
                }
                // A plain is_null() would also pass if the field was missing.
                None => assert_eq!(row.get(field), Some(&serde_json::Value::Null), "{row}"),
            }
        }
    }

    let output = run_diff(&baseline, &candidate, false);
    let table = String::from_utf8(output.stdout).unwrap();
    assert!(table.lines().next().unwrap().contains("SQNR (dB)"));
    assert!(table.lines().next().unwrap().contains("RMSE"));
    let columns = |name: &str| -> Vec<&str> {
        let line = table.lines().find(|line| line.contains(name)).unwrap();
        // Status, baseline dtype, arrow, candidate dtype, delta, cosine, max diff, SQNR, RMSE
        line.split_whitespace().skip(7).take(2).collect()
    };
    assert_eq!(columns("a_same"), ["N/A", "0.00000e0"]);
    assert_eq!(columns("b_changed"), ["20.00", "3.53553e-1"]);
    assert_eq!(columns("c_zero_baseline"), ["N/A", "3.53553e0"]);
    assert_eq!(columns("d_zero_candidate"), ["0.00", "3.53553e0"]);
    assert_eq!(columns("e_ids"), ["N/A", "N/A"]);
    assert_eq!(columns("f_removed"), ["N/A", "N/A"]);
}

#[test]
fn test_diff_compares_decodable_integer_values() {
    let baseline = TensorData {
        name: "weight".into(),
        dtype: DType::I8,
        shape: vec![1],
        raw: vec![255], // -1 as a signed byte
    };
    let candidate = TensorData {
        dtype: DType::U8,
        raw: vec![2],
        ..baseline.clone()
    };
    let output = run_diff(&[baseline], &[candidate], true);
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(rows[0]["size_delta_bytes"], 0);
    assert_eq!(rows[0]["cosine_similarity"], -1.0);
    assert_eq!(rows[0]["max_abs_diff"], 3.0);
}

#[test]
fn test_diff_compares_matching_non_float_tensors() {
    let baseline = [
        TensorData {
            name: "a_bool_match".into(),
            dtype: DType::BOOL,
            shape: vec![2],
            raw: vec![0, 1],
        },
        TensorData {
            name: "b_bool_diff".into(),
            dtype: DType::BOOL,
            shape: vec![2],
            raw: vec![0, 1],
        },
        TensorData {
            name: "c_i16_diff".into(),
            dtype: DType::I16,
            shape: vec![2],
            raw: [(-300_i16).to_le_bytes(), 12_i16.to_le_bytes()].concat(),
        },
        TensorData {
            name: "d_i32_match".into(),
            dtype: DType::I32,
            shape: vec![2],
            raw: [10_i32.to_le_bytes(), (-20_i32).to_le_bytes()].concat(),
        },
        TensorData {
            name: "e_i64_diff".into(),
            dtype: DType::I64,
            shape: vec![2],
            raw: [10_000_000_000_i64.to_le_bytes(), (-5_i64).to_le_bytes()].concat(),
        },
        TensorData {
            name: "f_u16_diff".into(),
            dtype: DType::U16,
            shape: vec![1],
            raw: 100_u16.to_le_bytes().to_vec(),
        },
        TensorData {
            name: "g_u32_match".into(),
            dtype: DType::U32,
            shape: vec![1],
            raw: 42_u32.to_le_bytes().to_vec(),
        },
        TensorData {
            name: "h_u64_diff".into(),
            dtype: DType::U64,
            shape: vec![1],
            raw: 1_000_000_000_000_u64.to_le_bytes().to_vec(),
        },
        TensorData {
            name: "i_empty_i64".into(),
            dtype: DType::I64,
            shape: vec![0],
            raw: Vec::new(),
        },
    ];
    let candidate = [
        TensorData {
            name: "a_bool_match".into(),
            dtype: DType::BOOL,
            shape: vec![2],
            raw: vec![0, 2],
        },
        TensorData {
            name: "b_bool_diff".into(),
            dtype: DType::BOOL,
            shape: vec![2],
            raw: vec![1, 1],
        },
        TensorData {
            name: "c_i16_diff".into(),
            dtype: DType::I16,
            shape: vec![2],
            raw: [(-295_i16).to_le_bytes(), 12_i16.to_le_bytes()].concat(),
        },
        baseline[3].clone(),
        TensorData {
            name: "e_i64_diff".into(),
            dtype: DType::I64,
            shape: vec![2],
            raw: [10_000_000_003_i64.to_le_bytes(), (-5_i64).to_le_bytes()].concat(),
        },
        TensorData {
            name: "f_u16_diff".into(),
            dtype: DType::U16,
            shape: vec![1],
            raw: 109_u16.to_le_bytes().to_vec(),
        },
        baseline[6].clone(),
        TensorData {
            name: "h_u64_diff".into(),
            dtype: DType::U64,
            shape: vec![1],
            raw: 1_000_000_000_007_u64.to_le_bytes().to_vec(),
        },
        baseline[8].clone(),
    ];

    let json_output = run_diff(&baseline, &candidate, true);
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&json_output.stdout).unwrap();
    assert_eq!(rows.len(), 9);

    assert_eq!(rows[0]["exact_match"], true);
    assert_eq!(rows[0]["reason"], "exact match (non-float)");
    assert!(rows[0]["cosine_similarity"].is_null());
    assert!(rows[0]["max_abs_diff"].is_null());

    assert_eq!(rows[1]["exact_match"], false);
    assert_eq!(rows[1]["reason"], "values differ (non-float)");
    assert!(rows[1]["max_abs_diff"].is_null());

    assert_eq!(rows[2]["exact_match"], false);
    assert_eq!(rows[2]["max_abs_diff"], 5.0);
    assert_eq!(rows[2]["reason"], "values differ (non-float)");

    assert_eq!(rows[3]["exact_match"], true);
    assert_eq!(rows[3]["max_abs_diff"], 0.0);
    assert_eq!(rows[3]["reason"], "exact match (non-float)");

    assert_eq!(rows[4]["exact_match"], false);
    assert_eq!(rows[4]["max_abs_diff"], 3.0);
    assert_eq!(rows[4]["reason"], "values differ (non-float)");

    assert_eq!(rows[5]["exact_match"], false);
    assert_eq!(rows[5]["max_abs_diff"], 9.0);

    assert_eq!(rows[6]["exact_match"], true);
    assert_eq!(rows[6]["max_abs_diff"], 0.0);

    assert_eq!(rows[7]["exact_match"], false);
    assert_eq!(rows[7]["max_abs_diff"], 7.0);

    assert!(rows[8]["exact_match"].is_null());
    assert_eq!(rows[8]["reason"], "empty tensor");

    let text_output = run_diff(&baseline, &candidate, false);
    let table = String::from_utf8(text_output.stdout).unwrap();
    assert!(table.contains("d_i32_match (exact match (non-float))"));
    assert!(table.contains("e_i64_diff (values differ (non-float))"));
    assert!(table.contains("3.00000e0"));
}

#[test]
fn test_quantize_degenerate_shapes_fp16_int8_int4() {
    let cases: [(&str, Vec<usize>, Vec<f32>); 6] = [
        ("all_zero", vec![4, 4], vec![0.0; 16]),
        ("single_element", vec![1], vec![0.42]),
        ("single_zero", vec![1], vec![0.0]),
        (
            "odd_length",
            vec![3, 5],
            (0..15).map(|i| (i as f32 - 7.0) * 0.25).collect(),
        ),
        (
            "large_magnitude",
            vec![2, 3],
            vec![1e10, -1e10, 1e30, -1e30, f32::MAX, -f32::MAX],
        ),
        (
            "non_finite",
            vec![2, 2],
            vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0],
        ),
    ];

    for (label, shape, weights) in cases {
        let fp16_b = quantize_fp16_bytes(&weights);
        let fp16_r = dequantize_fp16_bytes(&fp16_b);
        assert_eq!(fp16_r.len(), weights.len(), "{label} fp16 len");
        assert!(
            fp16_r.iter().all(|v| v.is_finite()),
            "{label} fp16 produced non-finite value"
        );
        assert!(cosine_similarity(&weights, &fp16_r).is_finite());

        for per_ch in [false, true] {
            let q8 = quantize_int8_symmetric(&weights, &shape, per_ch);
            let r8 = dequantize_int8(&q8, &shape);
            assert_eq!(r8.len(), weights.len(), "{label} int8 len");
            assert!(
                r8.iter().all(|v| v.is_finite()),
                "{label} int8 (per_ch={per_ch}) produced non-finite value"
            );
            assert!(cosine_similarity(&weights, &r8).is_finite());
        }

        let q4 = quantize_int4_packed(&weights, 32);
        let r4 = dequantize_int4_packed(&q4, 32);
        assert_eq!(r4.len(), weights.len(), "{label} int4 len");
        assert!(
            r4.iter().all(|v| v.is_finite()),
            "{label} int4 produced non-finite value"
        );
        assert!(cosine_similarity(&weights, &r4).is_finite());
    }
}

#[test]
fn test_results_json_schema_roundtrip_and_nan_inf_safety() {
    let dir = TempDir::new("crushml_degenerate_roundtrip");

    let scenarios: [(&str, Vec<TensorData>); 5] = [
        (
            "all_zero",
            vec![
                TensorData::from_f32("layer1.weight", vec![4, 4], &[0.0; 16]),
                TensorData::from_f32("layer1.bias", vec![4], &[0.0; 4]),
            ],
        ),
        (
            "single_element",
            vec![TensorData::from_f32("scalar.weight", vec![1], &[0.75])],
        ),
        (
            "odd_length",
            vec![
                TensorData::from_f32(
                    "odd.weight",
                    vec![3, 5],
                    &(0..15).map(|i| (i as f32 - 7.0) * 0.1).collect::<Vec<_>>(),
                ),
                TensorData::from_f32("odd.bias", vec![3], &[0.1, -0.2, 0.3]),
            ],
        ),
        (
            "large_magnitude",
            vec![
                TensorData::from_f32(
                    "huge.weight",
                    vec![2, 3],
                    &[1e10, -1e10, 1e30, -1e30, f32::MAX, -f32::MAX],
                ),
                TensorData::from_f32("huge.bias", vec![2], &[1e20, -1e20]),
            ],
        ),
        (
            "non_finite",
            vec![
                TensorData::from_f32(
                    "nan_inf.weight",
                    vec![2, 2],
                    &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5],
                ),
                TensorData::from_f32("nan_inf.bias", vec![2], &[f32::NAN, f32::INFINITY]),
            ],
        ),
    ];

    for (name, tensors) in scenarios {
        let model_path = dir.path().join(format!("{name}.safetensors"));
        write_safetensors(&model_path, &tensors, None).unwrap();

        let out_dir = dir.path().join(format!("out_{name}"));
        let res = run_crush(&CrushConfig {
            model_path: Some(model_path),
            output_dir: out_dir,
            ..Default::default()
        })
        .unwrap_or_else(|e| panic!("run_crush failed on {name}: {e}"));

        let json_str = fs::read_to_string(&res.results_path)
            .unwrap_or_else(|e| panic!("failed to read results.json for {name}: {e}"));
        assert!(
            !json_str.contains("NaN") && !json_str.contains("Infinity"),
            "{name} results.json contains NaN or Infinity: {json_str}"
        );

        let parsed: CrushResult = serde_json::from_str(&json_str)
            .unwrap_or_else(|e| panic!("CrushResult roundtrip failed for {name}: {e}"));

        assert_eq!(parsed.run_id, res.run_id);
        assert_eq!(parsed.variants.len(), 5);
        assert!(parsed.baseline_size_kb.is_finite());
        assert!(parsed.best_size_kb.is_finite());
        assert!(parsed.compression_ratio.is_finite());

        for v in &parsed.variants {
            if name == "non_finite" {
                assert_eq!(v.sqnr_db, None);
                assert_eq!(v.rmse, None);
            } else {
                let rmse = v.rmse.unwrap();
                assert!(rmse.is_finite() && rmse >= 0.0);
                assert!(v.sqnr_db.map_or(true, f64::is_finite));
                if name == "all_zero" || v.variant == "fp32_baseline" {
                    assert_eq!(v.sqnr_db, None);
                    assert_eq!(rmse, 0.0);
                }
            }
            assert!(
                v.size_kb.is_finite(),
                "{name} {} size_kb non-finite",
                v.variant
            );
            assert!(
                v.size_reduction_pct.is_finite(),
                "{name} {} size_reduction_pct non-finite",
                v.variant
            );
            assert!(
                v.cosine_sim.is_finite(),
                "{name} {} cosine_sim non-finite",
                v.variant
            );
            assert!(
                v.max_abs_diff.is_finite(),
                "{name} {} max_abs_diff non-finite",
                v.variant
            );
            assert!(
                v.p50_ms.is_finite(),
                "{name} {} p50_ms non-finite",
                v.variant
            );
            assert!(
                v.p95_ms.is_finite(),
                "{name} {} p95_ms non-finite",
                v.variant
            );
        }
    }
}

/// Writes every variant from tensors held in memory, the way the sweep did
/// before it streamed, and checks the streamed files against them.
#[test]
fn test_streamed_outputs_match_in_memory_quantization() {
    let dir = std::env::temp_dir().join(format!("crushml-stream-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("model.safetensors");

    let ramp = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 0.37).sin() * 0.2).collect() };
    let ids = TensorData {
        name: "ids".into(),
        dtype: DType::I64,
        shape: vec![3],
        raw: (0..24).collect(),
    };
    write_safetensors(
        &model,
        &[
            TensorData::from_f32("a.weight", vec![5, 71], &ramp(355)),
            TensorData::from_f32("a.bias", vec![5], &ramp(5)),
            ids.clone(),
        ],
        None,
    )
    .unwrap();

    let result = run_crush(&CrushConfig {
        model_path: Some(model.clone()),
        output_dir: dir.join("out"),
        ..CrushConfig::default()
    })
    .unwrap();

    // Name order, floating-point tensors first and the rest after them.
    let floats: Vec<TensorData> = read_safetensors(&model)
        .unwrap()
        .into_iter()
        .filter(|t| t.dtype.is_float())
        .collect();
    let mut int8 = Vec::new();
    let mut int4 = Vec::new();
    for t in &floats {
        let values = t.to_f32().unwrap();
        let q = quantize_int8_symmetric(&values, &t.shape, true);
        int8.push(TensorData {
            dtype: DType::I8,
            raw: q.data.iter().map(|&v| v as u8).collect(),
            ..t.clone()
        });
        int8.push(TensorData::from_f32(
            format!("{}.scale", t.name),
            vec![q.scales.len()],
            &q.scales,
        ));
        let q4 = quantize_int4_packed(&values, 32);
        int4.push(TensorData {
            name: t.name.clone(),
            dtype: DType::U8,
            shape: vec![q4.packed.len()],
            raw: q4.packed,
        });
        int4.push(TensorData::from_f32(
            format!("{}.scale", t.name),
            vec![q4.scales.len()],
            &q4.scales,
        ));
    }

    for (variant, file, mut expected) in [
        ("int8_channel", "model_int8_channel.safetensors", int8),
        ("int4_packed", "model_int4_packed.safetensors", int4),
    ] {
        expected.push(ids.clone());
        let reference = dir.join(file);
        let mut metadata = std::collections::BTreeMap::from([
            ("crushml_variant".to_string(), variant.to_string()),
            (
                "crushml_version".to_string(),
                env!("CARGO_PKG_VERSION").to_string(),
            ),
        ]);
        if variant == "int4_packed" {
            let shapes: std::collections::BTreeMap<String, Vec<usize>> = floats
                .iter()
                .map(|t| (t.name.clone(), t.shape.clone()))
                .collect();
            metadata.insert(
                crushml::engine::INT4_SHAPES_METADATA_KEY.to_string(),
                serde_json::to_string(&shapes).unwrap(),
            );
        }
        write_safetensors(&reference, &expected, Some(metadata)).unwrap();
        let streamed = std::path::Path::new(&result.output_dir).join(file);
        assert!(
            std::fs::read(streamed).unwrap() == std::fs::read(reference).unwrap(),
            "{file} differs"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_run_crush_normalizes_relative_dot_paths_in_results_json() {
    use std::path::Component;

    let dir = TempDir::new("crushml_norm_paths");
    fs::create_dir_all(dir.path().join("sub")).unwrap();
    let dot_out = dir.path().join("sub").join("..").join(".").join("out");
    let model_path = dir.path().join("model.safetensors");
    let weights = TensorData::from_f32("proj.weight", vec![4, 8], &[0.1; 32]);
    write_safetensors(&model_path, &[weights], None).unwrap();
    let dot_model = dir.path().join("sub").join("..").join("model.safetensors");

    let res = run_crush(&CrushConfig {
        model_path: Some(dot_model),
        output_dir: dot_out,
        ..Default::default()
    })
    .unwrap();

    let saved: CrushResult =
        serde_json::from_slice(&fs::read(&res.results_path).expect("read results.json"))
            .expect("parse results.json");

    let mut all_paths = vec![
        saved.source_model.as_str(),
        saved.output_dir.as_str(),
        saved.best_artifact_path.as_str(),
        saved.rust_snippet_path.as_str(),
        saved.ts_snippet_path.as_str(),
        saved.report_path.as_str(),
        saved.results_path.as_str(),
    ];
    for v in &saved.variants {
        all_paths.push(v.artifact.as_str());
    }

    for p_str in all_paths {
        let p = Path::new(p_str);
        assert!(p.is_absolute(), "expected absolute path, got {p_str}");
        assert!(
            !p.components()
                .any(|c| matches!(c, Component::CurDir | Component::ParentDir)),
            "expected normalized path without dot segments, got {p_str}"
        );
    }
}

#[test]
fn test_non_demo_references_original_model_without_rewriting_fp32() {
    let dir = TempDir::new("crushml_no_fp32_rewrite");
    let model_path = dir.path().join("custom_model.safetensors");

    let values: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.13).sin() * 0.5).collect();
    let weights = TensorData::from_f32("fc.weight", vec![16, 64], &values);
    let bias = TensorData::from_f32("fc.bias", vec![16], &values[..16]);
    write_safetensors(&model_path, &[weights, bias], None).unwrap();

    let original_bytes = fs::metadata(&model_path).unwrap().len();
    let expected_kb = ((original_bytes as f64 / 1024.0) * 100.0).round() / 100.0;
    let expected_model_path = fs::canonicalize(&model_path).unwrap();

    let out_dir = dir.path().join("out");
    let res = run_crush(&CrushConfig {
        model_path: Some(model_path),
        output_dir: out_dir,
        demo: false,
        ..Default::default()
    })
    .unwrap();

    assert!(
        !Path::new(&res.output_dir)
            .join("model_fp32.safetensors")
            .exists(),
        "non-demo sweep must not write model_fp32.safetensors"
    );

    let fp32 = res
        .variants
        .iter()
        .find(|v| v.variant == "fp32_baseline")
        .expect("fp32_baseline variant missing");

    assert_eq!(
        fs::canonicalize(&fp32.artifact).unwrap(),
        expected_model_path
    );
    assert!((fp32.size_kb - expected_kb).abs() < 1e-6);
    assert!((res.baseline_size_kb - expected_kb).abs() < 1e-6);
    assert!((fp32.size_reduction_pct - 0.0).abs() < 1e-6);
    assert!((fp32.cosine_sim - 1.0).abs() < 1e-6);
    assert!(fp32.max_abs_diff.abs() < 1e-6);
    assert_eq!(
        fp32.sha256, None,
        "the input file wasn't written by the run"
    );

    for v in res.variants.iter().filter(|v| v.variant != "fp32_baseline") {
        let digest = crushml::sha256::file_sha256_hex(Path::new(&v.artifact)).unwrap();
        assert_eq!(v.sha256, Some(digest), "{}", v.variant);
        assert!(
            Path::new(&v.artifact).is_file(),
            "missing quantized artifact for {}",
            v.variant
        );
        let expected_saved =
            ((1.0 - (v.size_kb / res.baseline_size_kb.max(1e-6))) * 100.0 * 100.0).round() / 100.0;
        assert!(
            (v.size_reduction_pct - expected_saved).abs() < 1e-6,
            "unexpected size_reduction_pct for {}: {} vs {}",
            v.variant,
            v.size_reduction_pct,
            expected_saved
        );
    }
}

#[test]
fn test_gguf_cli_demo_exports_both_formats() {
    let directory = TempDir::new("gguf_cli");

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "--format", "gguf", "--json", "--output"])
        .arg(directory.path())
        .output()
        .unwrap();

    assert!(output.status.success(), "{:?}", output.stderr);

    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();

    assert_eq!(result["tensor_count"].as_u64(), Some(6));

    let artifacts = result["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 2);

    for (artifact, expected) in artifacts.iter().zip(["Q4_0", "Q8_0"]) {
        assert_eq!(artifact["quantization"].as_str(), Some(expected));

        let path = Path::new(artifact["path"].as_str().unwrap());
        let bytes = fs::read(path).unwrap();

        assert_eq!(&bytes[..4], b"GGUF");
        assert_eq!(artifact["size_bytes"].as_u64(), Some(bytes.len() as u64));
    }
}

#[test]
fn test_cli_defaults_to_safetensors() {
    let directory = TempDir::new("default_cli");

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "--json", "--output"])
        .arg(directory.path())
        .output()
        .unwrap();

    assert!(output.status.success());

    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();

    assert_eq!(result["backend"].as_str(), Some("rust-safetensors"));
    assert_eq!(result["variants"].as_array().unwrap().len(), 5);

    for variant in result["variants"].as_array().unwrap() {
        let path = variant["artifact"].as_str().unwrap();
        assert!(path.ends_with(".safetensors"));
        assert!(Path::new(path).exists());
    }
}

#[test]
fn test_gguf_cli_rejects_unsupported_options() {
    let directory = TempDir::new("gguf_invalid");

    for extra in [
        vec!["--ui"],
        vec!["--max-drop", "0.1"],
        vec!["--format", "invalid"],
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_crushml"))
            .args(["run", "--demo", "--format", "gguf", "--output"])
            .arg(directory.path())
            .args(extra)
            .output()
            .unwrap();

        assert!(!output.status.success());
    }
}

#[test]
fn test_gguf_export_from_safetensors_file() {
    let directory = TempDir::new("gguf_input");
    let input = directory.path().join("input.safetensors");

    let tensor = TensorData::from_f32("weight", vec![2, 32], &[0.5; 64]);

    write_safetensors(&input, &[tensor], None).unwrap();

    let result = crushml::engine::run_gguf_export(&CrushConfig {
        model_path: Some(input),
        output_dir: directory.path().join("output"),
        ..Default::default()
    })
    .unwrap();

    assert_eq!(result.tensor_count, 1);
    assert_eq!(result.artifacts.len(), 2);

    for artifact in result.artifacts {
        let bytes = fs::read(artifact.path).unwrap();
        assert_eq!(&bytes[..4], b"GGUF");
        assert_eq!(bytes.len() as u64, artifact.size_bytes);
    }
}

#[test]
fn test_gguf_export_reader_roundtrip() {
    use crushml::gguf::{write_gguf, GgufQuantization};
    use crushml::gguf_reader::{read_gguf, GgufType};

    let dir = TempDir::new("gguf_readback");

    let weights: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 8.0).collect();

    let ids: [i64; 3] = [0, -1, 9007199254740993];
    let raw_ids: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();

    let tensors = vec![
        TensorData::from_f32("weight", vec![2, 32], &weights),
        TensorData::from_f32("bias", vec![3], &[1.0, -2.0, 3.0]),
        TensorData {
            name: "position_ids".into(),
            dtype: DType::I64,
            shape: vec![3],
            raw: raw_ids.clone(),
        },
    ];

    for (name, quantization, tolerance) in [
        ("q4", GgufQuantization::Q4_0, 0.5_f32),
        ("q8", GgufQuantization::Q8_0, 0.04_f32),
    ] {
        let path = dir.path().join(format!("{name}.gguf"));
        write_gguf(&path, &tensors, quantization).unwrap();

        let file = read_gguf(&path).unwrap();

        assert_eq!(file.tensors.len(), 3);

        let weight = file.tensor("weight").unwrap();
        assert_eq!(weight.shape, vec![2, 32]);

        match name {
            "q4" => assert!(matches!(&weight.dtype, GgufType::Q4_0)),
            _ => assert!(matches!(&weight.dtype, GgufType::Q8_0)),
        }

        let decoded = weight.to_f32().unwrap();
        assert_eq!(decoded.len(), weights.len());

        let error = decoded
            .iter()
            .zip(&weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        println!("{name}: maximum absolute error = {error}");
        assert!(error <= tolerance);

        let bias = file.tensor("bias").unwrap();
        assert_eq!(bias.to_f32().unwrap(), vec![1.0, -2.0, 3.0]);

        let position_ids = file.tensor("position_ids").unwrap();
        assert!(matches!(&position_ids.dtype, GgufType::Plain(DType::I64)));
        assert_eq!(position_ids.raw, raw_ids);
    }
}

#[test]
fn test_gguf_q4_1_and_q8_1_library_roundtrip_and_asymmetric_accuracy() {
    use crushml::gguf::{write_gguf, GgufQuantization};
    use crushml::gguf_reader::{read_gguf, GgufType};

    let dir = TempDir::new("gguf_q4_1_q8_1_readback");

    // Deterministic asymmetric shifted fixture: positive-shifted block 0 and negative-shifted block 1.
    let weights: Vec<f32> = (0..64)
        .map(|i| {
            if i < 32 {
                10.0 + i as f32 * 0.25
            } else {
                -12.0 + (i - 32) as f32 * 0.5
            }
        })
        .collect();

    let ids: [i64; 3] = [0, -1, 9007199254740993];
    let raw_ids: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();

    let tensors = vec![
        TensorData::from_f32("weight", vec![2, 32], &weights),
        TensorData::from_f32("bias", vec![3], &[1.0, -2.0, 3.0]),
        TensorData {
            name: "position_ids".into(),
            dtype: DType::I64,
            shape: vec![3],
            raw: raw_ids.clone(),
        },
    ];

    let mut errors = std::collections::BTreeMap::new();
    for (name, quantization, expected_type) in [
        ("q4_0", GgufQuantization::Q4_0, GgufType::Q4_0),
        ("q4_1", GgufQuantization::Q4_1, GgufType::Q4_1),
        ("q8_0", GgufQuantization::Q8_0, GgufType::Q8_0),
        ("q8_1", GgufQuantization::Q8_1, GgufType::Q8_1),
    ] {
        let path = dir.path().join(format!("{name}.gguf"));
        write_gguf(&path, &tensors, quantization).unwrap();

        let file = read_gguf(&path).unwrap();
        assert_eq!(file.tensors.len(), 3);

        let weight = file.tensor("weight").unwrap();
        assert_eq!(weight.shape, vec![2, 32]);
        assert_eq!(weight.dtype, expected_type);

        // Confirm Q8_1 auxiliary weighted-sum bytes match GGML `quantize_row_q8_1_ref`:
        // https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c#L299-L333
        if quantization == GgufQuantization::Q8_1 {
            assert_eq!(&weight.raw[2..4], &[0xf0, 0x5e]);
            assert_eq!(&weight.raw[38..40], &[0x41, 0xd8]);
        }

        let decoded = weight.to_f32().unwrap();
        assert_eq!(decoded.len(), weights.len());

        let max_err = decoded
            .iter()
            .zip(&weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let cos = cosine_similarity(&weights, &decoded);
        println!("{name}: max_abs_err={max_err:.6}, cosine={cos:.6}");
        errors.insert(name, (max_err, cos));

        let bias = file.tensor("bias").unwrap();
        assert_eq!(bias.to_f32().unwrap(), vec![1.0, -2.0, 3.0]);

        let position_ids = file.tensor("position_ids").unwrap();
        assert!(matches!(&position_ids.dtype, GgufType::Plain(DType::I64)));
        assert_eq!(position_ids.raw, raw_ids);
    }

    // On shifted asymmetric blocks, Q4_1 preserves range markedly better than Q4_0.
    assert!(errors["q4_1"].0 < errors["q4_0"].0);
    assert!(errors["q4_1"].1 > errors["q4_0"].1);
    assert!(errors["q4_1"].0 <= 0.501);
    // Q8_1 reconstructs with the same formula as Q8_0 (q * d).
    assert!((errors["q8_1"].0 - errors["q8_0"].0).abs() < 1e-6);
    assert!(errors["q8_1"].0 <= 0.08);
}

/// Writes `shards` plus an index that lists them, and returns the checkpoint directory.
fn write_sharded(dir: &Path, shards: &[(&str, Vec<TensorData>)]) -> PathBuf {
    let checkpoint = dir.join("sharded");
    fs::create_dir_all(&checkpoint).unwrap();
    let mut weight_map = serde_json::Map::new();
    for (file, tensors) in shards {
        write_safetensors(&checkpoint.join(file), tensors, None).unwrap();
        for t in tensors {
            weight_map.insert(t.name.clone(), (*file).into());
        }
    }
    write_index(&checkpoint, weight_map.into());
    checkpoint
}

fn write_index(checkpoint: &Path, weight_map: serde_json::Value) {
    let index = serde_json::json!({"metadata": {"total_size": 0}, "weight_map": weight_map});
    fs::write(
        checkpoint.join("model.safetensors.index.json"),
        index.to_string(),
    )
    .unwrap();
}

const SHARD_1: &str = "model-00001-of-00002.safetensors";
const SHARD_2: &str = "model-00002-of-00002.safetensors";

/// A two-layer MLP plus an I64 tensor. Neighbours in name order sit in different shards.
fn two_shards() -> [(&'static str, Vec<TensorData>); 2] {
    let wave = |n: usize, step: f32| -> Vec<f32> {
        (0..n).map(|i| (i as f32 * step).sin() * 0.4).collect()
    };
    let position_ids = TensorData {
        name: "embeddings.position_ids".into(),
        dtype: DType::I64,
        shape: vec![1, 4],
        raw: (0i64..4).flat_map(i64::to_le_bytes).collect(),
    };
    [
        (
            SHARD_1,
            vec![
                TensorData::from_f32("layer1.weight", vec![32, 16], &wave(512, 0.13)),
                TensorData::from_f32("layer2.a_bias", vec![8], &wave(8, 0.9)),
                position_ids,
            ],
        ),
        (
            SHARD_2,
            vec![
                TensorData::from_f32("layer1.z_bias", vec![32], &wave(32, 0.7)),
                TensorData::from_f32("layer2.Weight", vec![8, 32], &wave(256, 0.21)),
            ],
        ),
    ]
}

fn sweep(model: &Path, output_dir: PathBuf) -> Result<CrushResult, String> {
    run_crush(&CrushConfig {
        model_path: Some(model.to_path_buf()),
        output_dir,
        ..Default::default()
    })
}

#[test]
fn test_sharded_checkpoint_matches_single_file_sweep() {
    let dir = TempDir::new("crushml_sharded");
    let shards = two_shards();
    let checkpoint = write_sharded(dir.path(), &shards);
    let index = checkpoint.join("model.safetensors.index.json");
    let single_path = dir.path().join("single.safetensors");
    let mut merged: Vec<TensorData> = shards.iter().flat_map(|(_, t)| t.clone()).collect();
    merged.sort_by(|a, b| a.name.cmp(&b.name));
    write_safetensors(&single_path, &merged, None).unwrap();

    let single = sweep(&single_path, dir.path().join("out_single")).unwrap();
    assert!(
        single.variants[0].accuracy.is_some(),
        "the MLP probe should run so that layers spanning two shards are covered"
    );
    let shard_bytes: u64 = [SHARD_1, SHARD_2]
        .iter()
        .map(|f| fs::metadata(checkpoint.join(f)).unwrap().len())
        .sum();
    let shard_kb = (shard_bytes as f64 / 1024.0 * 100.0).round() / 100.0;

    for (input, out) in [(&checkpoint, "out_dir"), (&index, "out_index")] {
        let sharded = sweep(input, dir.path().join(out)).unwrap();
        assert_eq!(sharded.tensor_count, 5);
        assert_eq!(sharded.total_params, 512 + 8 + 4 + 32 + 256);
        assert_eq!(sharded.baseline_size_kb, shard_kb);
        assert_eq!(
            fs::canonicalize(&sharded.variants[0].artifact).unwrap(),
            fs::canonicalize(&index).unwrap()
        );
        for (a, b) in sharded.variants.iter().zip(&single.variants) {
            assert_eq!(a.variant, b.variant);
            assert_eq!(a.cosine_sim, b.cosine_sim, "{}", a.variant);
            assert_eq!(a.sqnr_db, b.sqnr_db, "{}", a.variant);
            assert_eq!(a.rmse, b.rmse, "{}", a.variant);
            assert_eq!(a.max_abs_diff, b.max_abs_diff, "{}", a.variant);
            assert_eq!(a.accuracy, b.accuracy, "{}", a.variant);
            if a.variant != "fp32_baseline" {
                assert!(
                    fs::read(&a.artifact).unwrap() == fs::read(&b.artifact).unwrap(),
                    "{} artifact differs from the single-file sweep",
                    a.variant
                );
            }
        }
    }
}

#[test]
fn test_sharded_checkpoint_in_gguf_export_and_diff() {
    let dir = TempDir::new("crushml_sharded_other");
    let shards = two_shards();
    let checkpoint = write_sharded(dir.path(), &shards);

    let export = crushml::engine::run_gguf_export(&CrushConfig {
        model_path: Some(checkpoint.clone()),
        output_dir: dir.path().join("out"),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(export.tensor_count, 5);

    let single = dir.path().join("single.safetensors");
    let merged: Vec<TensorData> = shards.iter().flat_map(|(_, t)| t.clone()).collect();
    write_safetensors(&single, &merged, None).unwrap();
    let rows = crushml::diff::diff_checkpoints(&single, &checkpoint).unwrap();
    assert_eq!(rows.len(), 5);
    assert!(rows
        .iter()
        .all(|r| r.status == "matched" && r.size_delta_bytes == 0));
}

#[test]
fn test_sharded_checkpoint_errors() {
    let dir = TempDir::new("crushml_sharded_errors");
    let checkpoint = write_sharded(dir.path(), &two_shards());
    let complete = serde_json::json!({
        "layer1.weight": SHARD_1, "layer2.a_bias": SHARD_1, "embeddings.position_ids": SHARD_1,
        "layer1.z_bias": SHARD_2, "layer2.Weight": SHARD_2,
    });
    let with = |name: &str, file: Option<&str>| {
        let mut map = complete.clone();
        match file {
            Some(file) => map[name] = file.into(),
            None => drop(map.as_object_mut().unwrap().remove(name)),
        }
        map
    };
    let outside = dir.path().join("outside.safetensors");
    write_safetensors(
        &outside,
        &[TensorData::from_f32("x", vec![1], &[1.0])],
        None,
    )
    .unwrap();

    write_index(&checkpoint, complete.clone());
    assert_eq!(read_safetensors(&checkpoint).unwrap().len(), 5);

    for (weight_map, expected) in [
        (
            with("a.first", Some(SHARD_1)),
            "does not contain tensor 'a.first'",
        ),
        (
            with("z.last", Some(SHARD_2)),
            "does not contain tensor 'z.last'",
        ),
        (
            with("layer1.weight", None),
            "contains tensor 'layer1.weight', but the index",
        ),
        (
            with("layer2.Weight", None),
            "contains tensor 'layer2.Weight', but the index",
        ),
        (
            with("x", Some("model-00003.safetensors")),
            "Shard 'model-00003.safetensors': Failed to read",
        ),
        (
            with("x", Some("../outside.safetensors")),
            "in the same directory",
        ),
        (
            with("x", Some(outside.to_str().unwrap())),
            "in the same directory",
        ),
        (
            with("x", Some("pytorch_model-00001.bin")),
            "expected a .safetensors file",
        ),
        (serde_json::json!([]), "Invalid shard index"),
    ] {
        write_index(&checkpoint, weight_map);
        let error = read_safetensors(&checkpoint).unwrap_err();
        assert!(error.contains(expected), "{error}");
    }

    write_index(&checkpoint, serde_json::json!({}));
    let error = sweep(&checkpoint, dir.path().join("out")).unwrap_err();
    assert!(error.contains("0 tensors"), "{error}");

    fs::remove_file(checkpoint.join("model.safetensors.index.json")).unwrap();
    let error = sweep(&checkpoint, dir.path().join("out")).unwrap_err();
    assert!(
        error.contains("does not contain model.safetensors.index.json"),
        "{error}"
    );
}

/// The Hugging Face cache stores `snapshots/<rev>/<name>` as links to `blobs/<hash>`.
#[cfg(unix)]
#[test]
fn test_sharded_checkpoint_in_hugging_face_cache_layout() {
    let dir = TempDir::new("crushml_sharded_cache");
    let blobs = write_sharded(dir.path(), &two_shards());
    let snapshot = dir.path().join("snapshot");
    fs::create_dir_all(&snapshot).unwrap();
    for (i, name) in [SHARD_1, SHARD_2, "model.safetensors.index.json"]
        .iter()
        .enumerate()
    {
        let blob = blobs.join(format!("blob{i}"));
        fs::rename(blobs.join(name), &blob).unwrap();
        std::os::unix::fs::symlink(&blob, snapshot.join(name)).unwrap();
    }

    let res = sweep(&snapshot, dir.path().join("out")).unwrap();

    assert_eq!(res.tensor_count, 5);
    let baseline = Path::new(&res.variants[0].artifact);
    assert_eq!(read_safetensors(baseline).unwrap().len(), 5);
}

#[test]
fn test_safetensors_preserves_metadata_roundtrip() {
    use std::collections::BTreeMap;

    let dir = TempDir::new("crushml_metadata_roundtrip");
    let model_path = dir.path().join("hf.safetensors");
    let weights = TensorData::from_f32("proj.weight", vec![4, 8], &[0.1; 32]);
    let input_meta = BTreeMap::from([
        ("format".to_string(), "pt".to_string()),
        ("source".to_string(), "hf-unit-test".to_string()),
    ]);
    write_safetensors(&model_path, &[weights], Some(input_meta)).unwrap();

    let loaded = read_safetensors_with_metadata(&model_path).unwrap();
    assert_eq!(loaded.tensors.len(), 1);
    assert_eq!(
        loaded.metadata.get("format").map(String::as_str),
        Some("pt")
    );
    assert_eq!(
        loaded.metadata.get("source").map(String::as_str),
        Some("hf-unit-test")
    );

    let res = run_crush(&CrushConfig {
        model_path: Some(model_path),
        output_dir: dir.path().join("out"),
        ..Default::default()
    })
    .unwrap();

    for v in res.variants.iter().filter(|v| v.variant != "fp32_baseline") {
        let out_file = read_safetensors_with_metadata(Path::new(&v.artifact)).unwrap();
        assert_eq!(
            out_file.metadata.get("format").map(String::as_str),
            Some("pt"),
            "variant {} dropped 'format'",
            v.variant
        );
        assert_eq!(
            out_file.metadata.get("source").map(String::as_str),
            Some("hf-unit-test"),
            "variant {} dropped 'source'",
            v.variant
        );
        assert_eq!(
            out_file.metadata.get("crushml_variant").map(String::as_str),
            Some(v.variant.as_str())
        );
        assert_eq!(
            out_file.metadata.get("crushml_version").map(String::as_str),
            Some(env!("CARGO_PKG_VERSION"))
        );
    }

    // Verify sharded checkpoints also merge __metadata__ cleanly across shards.
    let shard_dir = dir.path().join("sharded");
    fs::create_dir_all(&shard_dir).unwrap();
    let s1 = TensorData::from_f32("a.weight", vec![2, 4], &[0.2; 8]);
    let s2 = TensorData::from_f32("b.weight", vec![2, 4], &[0.3; 8]);
    write_safetensors(
        &shard_dir.join(SHARD_1),
        &[s1],
        Some(BTreeMap::from([
            ("format".to_string(), "pt".to_string()),
            ("origin".to_string(), "shard-1".to_string()),
        ])),
    )
    .unwrap();
    write_safetensors(
        &shard_dir.join(SHARD_2),
        &[s2],
        Some(BTreeMap::from([
            ("origin".to_string(), "shard-2".to_string()),
            ("extra".to_string(), "kept".to_string()),
        ])),
    )
    .unwrap();
    write_index(
        &shard_dir,
        serde_json::json!({
            "a.weight": SHARD_1,
            "b.weight": SHARD_2,
        }),
    );

    let sharded = read_safetensors_with_metadata(&shard_dir).unwrap();
    assert_eq!(sharded.tensors.len(), 2);
    assert_eq!(
        sharded.metadata.get("format").map(String::as_str),
        Some("pt")
    );
    assert_eq!(
        sharded.metadata.get("origin").map(String::as_str),
        Some("shard-1")
    );
    assert_eq!(
        sharded.metadata.get("extra").map(String::as_str),
        Some("kept")
    );
}

#[test]
fn test_mmap_reader_matches_streaming_across_all_dtypes_and_empty_tensors() {
    let dir = TempDir::new("crushml_mmap_dtypes");
    let model_path = dir.path().join("all_dtypes.safetensors");

    let tensors = vec![
        TensorData {
            name: "t_bool".into(),
            dtype: DType::BOOL,
            shape: vec![3],
            raw: vec![0, 1, 1],
        },
        TensorData {
            name: "t_bf16".into(),
            dtype: DType::BF16,
            shape: vec![2],
            raw: vec![0x80, 0x3F, 0x00, 0x40],
        },
        TensorData {
            name: "t_empty_f32".into(),
            dtype: DType::F32,
            shape: vec![0],
            raw: vec![],
        },
        TensorData {
            name: "t_f16".into(),
            dtype: DType::F16,
            shape: vec![2],
            raw: quantize_fp16_bytes(&[1.0, -0.5]),
        },
        TensorData::from_f32("t_f32", vec![2, 2], &[0.5, -1.25, 2.0, 0.0]),
        TensorData {
            name: "t_f64".into(),
            dtype: DType::F64,
            shape: vec![2],
            raw: [1.5_f64, -2.5]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        },
        TensorData {
            name: "t_i16".into(),
            dtype: DType::I16,
            shape: vec![2],
            raw: [-3_i16, 4].iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
        TensorData {
            name: "t_i32".into(),
            dtype: DType::I32,
            shape: vec![2],
            raw: [-100_i32, 200]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        },
        TensorData {
            name: "t_i64".into(),
            dtype: DType::I64,
            shape: vec![1, 3],
            raw: [10_i64, 20, 30]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        },
        TensorData {
            name: "t_i8".into(),
            dtype: DType::I8,
            shape: vec![3],
            raw: vec![0x80, 0x00, 0x7F],
        },
        TensorData {
            name: "t_u16".into(),
            dtype: DType::U16,
            shape: vec![2],
            raw: [1_u16, 512].iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
        TensorData {
            name: "t_u32".into(),
            dtype: DType::U32,
            shape: vec![2],
            raw: [7_u32, 99999]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        },
        TensorData {
            name: "t_u64".into(),
            dtype: DType::U64,
            shape: vec![1],
            raw: 42_u64.to_le_bytes().to_vec(),
        },
        TensorData {
            name: "t_u8".into(),
            dtype: DType::U8,
            shape: vec![3],
            raw: vec![0, 128, 255],
        },
    ];
    let input_meta = std::collections::BTreeMap::from([
        ("format".to_string(), "pt".to_string()),
        ("source".to_string(), "mmap-parity".to_string()),
    ]);
    write_safetensors(&model_path, &tensors, Some(input_meta)).unwrap();

    let mut stream = SafetensorsReader::open(&model_path).unwrap();
    // SAFETY: `model_path` is a private temp file that is not modified until both readers drop.
    let mut mapped = unsafe { SafetensorsReader::open_mmap(&model_path).unwrap() };

    assert_eq!(stream.metadata, mapped.metadata);
    assert_eq!(
        mapped.metadata.get("format").map(String::as_str),
        Some("pt")
    );
    assert_eq!(stream.tensors.len(), mapped.tensors.len());
    for (a, b) in stream.tensors.iter().zip(&mapped.tensors) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.dtype, b.dtype);
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.byte_len, b.byte_len);
    }

    // Non-sequential order exercising reverse and interleaved accesses.
    let count = stream.tensors.len();
    let order = [
        count - 1,
        0,
        count / 2,
        2,
        count - 3,
        1,
        3,
        4,
        5,
        6,
        8,
        9,
        10,
        12,
    ];
    for idx in order {
        let a = stream.read(idx).unwrap();
        let b = mapped.read(idx).unwrap();
        assert_eq!(a.name, b.name);
        assert_eq!(a.dtype, b.dtype);
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.raw, b.raw);

        let a_slice = stream
            .with_tensor_bytes(idx, |info, bytes| Ok((info.name.clone(), bytes.to_vec())))
            .unwrap();
        let b_slice = mapped
            .with_tensor_bytes(idx, |info, bytes| Ok((info.name.clone(), bytes.to_vec())))
            .unwrap();
        assert_eq!(a_slice, b_slice);
        assert_eq!(a_slice.1, a.raw);
    }

    // Out-of-bounds indices return Err instead of panicking.
    assert!(stream.read(count).is_err());
    assert!(mapped.read(count).is_err());
    assert!(stream.with_tensor_bytes(count, |_, _| Ok(())).is_err());
    assert!(mapped.with_tensor_bytes(count, |_, _| Ok(())).is_err());

    // Explicitly drop mapped handle before TempDir removes the file (Windows file locking).
    drop(mapped);
    drop(stream);
    assert!(fs::remove_file(&model_path).is_ok());
}

#[test]
fn test_mmap_and_streaming_reject_malformed_files_identically() {
    let dir = TempDir::new("crushml_mmap_malformed");

    let mut cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("short_header_len", vec![1, 2, 3, 4]),
        (
            "header_len_overflow",
            u64::MAX.to_le_bytes().into_iter().collect(),
        ),
    ];
    // Inflate declared header length beyond file length.
    let mut trunc_bytes = 1024_u64.to_le_bytes().to_vec();
    trunc_bytes.extend_from_slice(b"{\"w\":");
    cases.push(("truncated_header", trunc_bytes));

    let mut bad_utf8 = 4_u64.to_le_bytes().to_vec();
    bad_utf8.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
    cases.push(("invalid_utf8", bad_utf8));

    let build = |header: &[u8], payload: &[u8]| {
        let mut v = Vec::with_capacity(8 + header.len() + payload.len());
        v.extend_from_slice(&(header.len() as u64).to_le_bytes());
        v.extend_from_slice(header);
        v.extend_from_slice(payload);
        v
    };

    cases.push(("malformed_json", build(b"{not valid json", &[])));
    cases.push((
        "unsupported_dtype",
        build(
            br#"{"w":{"dtype":"F4","shape":[1],"data_offsets":[0,1]}}"#,
            &[0],
        ),
    ));
    cases.push((
        "inverted_offsets",
        build(
            br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
            &[0; 4],
        ),
    ));
    cases.push((
        "oob_offsets",
        build(
            br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[0; 4],
        ),
    ));
    cases.push((
        "u64_max_offset",
        build(
            br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,18446744073709551615]}}"#,
            &[0; 4],
        ),
    ));

    for (name, bytes) in cases {
        let path = dir.path().join(format!("{name}.safetensors"));
        fs::write(&path, bytes).unwrap();
        let stream_err = SafetensorsReader::open(&path)
            .err()
            .unwrap_or_else(|| panic!("stream reader unexpectedly accepted {name}"));
        // SAFETY: `path` is a private temp file and not mutated during this call.
        let mmap_err = unsafe { SafetensorsReader::open_mmap(&path) }
            .err()
            .unwrap_or_else(|| panic!("mmap reader unexpectedly accepted {name}"));
        assert_eq!(
            stream_err, mmap_err,
            "error mismatch between stream and mmap for {name}"
        );
    }
}

#[test]
fn test_run_crush_mmap_matches_streaming_outputs_and_metrics() {
    let dir = TempDir::new("crushml_mmap_e2e");
    let model_path = dir.path().join("model.safetensors");

    let ramp = |n: usize, phase: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (i as f32 * 0.23 + phase).sin() * 0.2)
            .collect()
    };
    let tensors = vec![
        TensorData::from_f32("layer1.weight", vec![16, 32], &ramp(512, 0.1)),
        TensorData::from_f32("layer1.bias", vec![16], &ramp(16, 0.2)),
        TensorData::from_f32("layer2.weight", vec![8, 16], &ramp(128, 0.3)),
        TensorData::from_f32("layer2.bias", vec![8], &ramp(8, 0.4)),
        TensorData {
            name: "embeddings.position_ids".into(),
            dtype: DType::I64,
            shape: vec![1, 4],
            raw: [0_i64, 1, 2, 3]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        },
        TensorData {
            name: "flags.mask".into(),
            dtype: DType::BOOL,
            shape: vec![4],
            raw: vec![1, 0, 1, 1],
        },
    ];
    let input_meta = std::collections::BTreeMap::from([
        ("format".to_string(), "pt".to_string()),
        ("source".to_string(), "mmap-parity".to_string()),
    ]);
    write_safetensors(&model_path, &tensors, Some(input_meta)).unwrap();

    let stream_res = run_crush(&CrushConfig {
        model_path: Some(model_path.clone()),
        output_dir: dir.path().join("out_stream"),
        ..Default::default()
    })
    .unwrap();
    // SAFETY: `model_path` is a private temp file and not modified during this call.
    let mmap_res = unsafe {
        run_crush_mmap(&CrushConfig {
            model_path: Some(model_path),
            output_dir: dir.path().join("out_mmap"),
            ..Default::default()
        })
    }
    .unwrap();

    assert_eq!(stream_res.tensor_count, mmap_res.tensor_count);
    assert_eq!(stream_res.total_params, mmap_res.total_params);
    assert_eq!(stream_res.recommended_variant, mmap_res.recommended_variant);
    assert_eq!(stream_res.baseline_size_kb, mmap_res.baseline_size_kb);
    assert_eq!(stream_res.best_size_kb, mmap_res.best_size_kb);
    assert_eq!(stream_res.compression_ratio, mmap_res.compression_ratio);
    assert_eq!(stream_res.flips.len(), mmap_res.flips.len());
    for (fa, fb) in stream_res.flips.iter().zip(&mmap_res.flips) {
        assert_eq!(fa.sample_id, fb.sample_id);
        assert_eq!(fa.baseline_pred, fb.baseline_pred);
        assert_eq!(fa.compressed_pred, fb.compressed_pred);
        assert_eq!(fa.variant, fb.variant);
    }

    assert_eq!(stream_res.variants.len(), mmap_res.variants.len());
    for (va, vb) in stream_res.variants.iter().zip(&mmap_res.variants) {
        assert_eq!(va.variant, vb.variant);
        assert_eq!(va.dtype, vb.dtype);
        assert_eq!(va.size_kb, vb.size_kb);
        assert_eq!(va.size_reduction_pct, vb.size_reduction_pct);
        assert_eq!(va.accuracy, vb.accuracy);
        assert_eq!(va.accuracy_delta, vb.accuracy_delta);
        assert_eq!(va.cosine_sim, vb.cosine_sim);
        assert_eq!(va.sqnr_db, vb.sqnr_db);
        assert_eq!(va.rmse, vb.rmse);
        assert_eq!(va.max_abs_diff, vb.max_abs_diff);
        assert_eq!(va.flipped_samples, vb.flipped_samples);
    }

    for file in [
        "model_fp16.safetensors",
        "model_int8_tensor.safetensors",
        "model_int8_channel.safetensors",
        "model_int4_packed.safetensors",
    ] {
        let a = fs::read(Path::new(&stream_res.output_dir).join(file)).unwrap();
        let b = fs::read(Path::new(&mmap_res.output_dir).join(file)).unwrap();
        assert_eq!(a, b, "{file} bytes differed between stream and mmap");
    }

    // Confirm I64/BOOL tensors and __metadata__ were preserved verbatim in the quantized artifact.
    let best = read_safetensors_with_metadata(Path::new(&mmap_res.best_artifact_path)).unwrap();
    assert_eq!(best.metadata.get("format").map(String::as_str), Some("pt"));
    assert_eq!(
        best.metadata.get("source").map(String::as_str),
        Some("mmap-parity")
    );
    assert_eq!(
        best.metadata.get("crushml_variant").map(String::as_str),
        Some(mmap_res.recommended_variant.as_str())
    );
    assert_eq!(
        best.metadata.get("crushml_version").map(String::as_str),
        Some(env!("CARGO_PKG_VERSION"))
    );
    assert!(best
        .tensors
        .iter()
        .any(|t| t.name == "embeddings.position_ids" && t.dtype == DType::I64));
    assert!(best
        .tensors
        .iter()
        .any(|t| t.name == "flags.mask" && t.dtype == DType::BOOL && t.raw == vec![1, 0, 1, 1]));

    // Ensure run_crush_mmap rejects demo mode cleanly.
    // SAFETY: No file is mapped when `demo: true`.
    let demo_err = unsafe {
        run_crush_mmap(&CrushConfig {
            demo: true,
            output_dir: dir.path().join("out_demo_rejected"),
            ..Default::default()
        })
    };
    assert!(demo_err.is_err());
    assert!(!dir.path().join("out_demo_rejected").exists());
}

#[test]
fn test_cli_mmap_matches_default_and_rejects_demo() {
    let dir = TempDir::new("crushml_cli_mmap");
    let demo_out = dir.path().join("demo_mmap_out");
    let bad = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "--mmap", "--output"])
        .arg(&demo_out)
        .output()
        .expect("run crushml --demo --mmap");
    assert!(!bad.status.success());
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("--mmap"),
        "expected --mmap error, got {}",
        String::from_utf8_lossy(&bad.stderr)
    );
    assert!(!demo_out.exists());

    let model_path = dir.path().join("cli_model.safetensors");
    let values: Vec<f32> = (0..256).map(|i| (i as f32 * 0.17).cos() * 0.3).collect();
    write_safetensors(
        &model_path,
        &[
            TensorData::from_f32("fc.weight", vec![8, 32], &values),
            TensorData::from_f32("fc.bias", vec![8], &values[..8]),
            TensorData {
                name: "meta.ids".into(),
                dtype: DType::I64,
                shape: vec![2],
                raw: [1_i64, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
            },
        ],
        None,
    )
    .unwrap();

    let stream_out = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("run")
        .arg(&model_path)
        .args(["--json", "--output"])
        .arg(dir.path().join("stream_out"))
        .output()
        .expect("run crushml default");
    assert!(
        stream_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&stream_out.stderr)
    );

    let mmap_out = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("run")
        .arg(&model_path)
        .args(["--mmap", "--json", "--output"])
        .arg(dir.path().join("mmap_out"))
        .output()
        .expect("run crushml --mmap");
    assert!(
        mmap_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&mmap_out.stderr)
    );

    let a: CrushResult = serde_json::from_slice(&stream_out.stdout).unwrap();
    let b: CrushResult = serde_json::from_slice(&mmap_out.stdout).unwrap();
    assert_eq!(a.recommended_variant, b.recommended_variant);
    assert_eq!(a.compression_ratio, b.compression_ratio);
    assert_eq!(a.tensor_count, b.tensor_count);
    assert_eq!(a.total_params, b.total_params);
    for (va, vb) in a.variants.iter().zip(&b.variants) {
        assert_eq!(va.variant, vb.variant);
        assert_eq!(va.size_kb, vb.size_kb);
        assert_eq!(va.cosine_sim, vb.cosine_sim);
        assert_eq!(va.sqnr_db, vb.sqnr_db);
        assert_eq!(va.rmse, vb.rmse);
        assert_eq!(va.max_abs_diff, vb.max_abs_diff);
        assert_eq!(va.flipped_samples, vb.flipped_samples);
    }
}

#[test]
fn test_back_to_back_runs_create_distinct_output_dirs_without_overwriting_input() {
    let dir = TempDir::new("crushml_run_dir_collision");
    let input_path = dir.path().join("model_fp16.safetensors");
    write_safetensors(
        &input_path,
        &[TensorData::from_f32("fc.weight", vec![4, 4], &[0.25; 16])],
        None,
    )
    .unwrap();
    let original_bytes = fs::read(&input_path).unwrap();

    let out_dir = dir.path().join("out");
    let r1 = run_crush(&CrushConfig {
        model_path: Some(input_path.clone()),
        output_dir: out_dir.clone(),
        ..Default::default()
    })
    .unwrap();
    // SAFETY: `input_path` is a private temp file and not modified during this call.
    let r2 = unsafe {
        run_crush_mmap(&CrushConfig {
            model_path: Some(input_path.clone()),
            output_dir: out_dir,
            ..Default::default()
        })
    }
    .unwrap();

    assert_ne!(r1.run_id, r2.run_id);
    assert_ne!(r1.output_dir, r2.output_dir);
    assert!(Path::new(&r1.results_path).is_file());
    assert!(Path::new(&r2.results_path).is_file());
    assert_eq!(fs::read(&input_path).unwrap(), original_bytes);
}

#[test]
fn test_sharded_checkpoint_mmap_matches_streaming() {
    let dir = TempDir::new("crushml_sharded_mmap");
    let shards = two_shards();
    let checkpoint = dir.path().join("checkpoint");
    fs::create_dir_all(&checkpoint).unwrap();
    let mut weight_map = serde_json::Map::new();
    for (i, (file, tensors)) in shards.iter().enumerate() {
        let meta = if i == 0 {
            std::collections::BTreeMap::from([
                ("format".to_string(), "pt".to_string()),
                ("origin".to_string(), "shard-1".to_string()),
            ])
        } else {
            std::collections::BTreeMap::from([
                ("origin".to_string(), "shard-2".to_string()),
                ("extra".to_string(), "kept".to_string()),
            ])
        };
        write_safetensors(&checkpoint.join(file), tensors, Some(meta)).unwrap();
        for t in tensors {
            weight_map.insert(t.name.clone(), (*file).into());
        }
    }
    write_index(&checkpoint, serde_json::Value::Object(weight_map));

    let mut stream = CheckpointReader::open(&checkpoint).unwrap();
    // SAFETY: Private temp shard files are not modified until both readers are dropped.
    let mut mapped = unsafe { CheckpointReader::open_mmap(&checkpoint).unwrap() };

    assert_eq!(stream.metadata, mapped.metadata);
    assert_eq!(
        mapped.metadata.get("format").map(String::as_str),
        Some("pt")
    );
    assert_eq!(
        mapped.metadata.get("origin").map(String::as_str),
        Some("shard-1")
    );
    assert_eq!(
        mapped.metadata.get("extra").map(String::as_str),
        Some("kept")
    );
    assert_eq!(stream.tensors.len(), mapped.tensors.len());
    assert_eq!(stream.size_bytes().unwrap(), mapped.size_bytes().unwrap());
    for (a, b) in stream.tensors.iter().zip(&mapped.tensors) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.dtype, b.dtype);
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.byte_len, b.byte_len);
    }

    for idx in 0..stream.tensors.len() {
        let a = stream.read(idx).unwrap();
        let b = mapped.read(idx).unwrap();
        assert_eq!(a.name, b.name);
        assert_eq!(a.dtype, b.dtype);
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.raw, b.raw);

        let a_slice = stream
            .with_tensor_bytes(idx, |info, bytes| Ok((info.name.clone(), bytes.to_vec())))
            .unwrap();
        let b_slice = mapped
            .with_tensor_bytes(idx, |info, bytes| Ok((info.name.clone(), bytes.to_vec())))
            .unwrap();
        assert_eq!(a_slice, b_slice);
        assert_eq!(a_slice.1, a.raw);
    }

    assert!(stream.read(stream.tensors.len()).is_err());
    assert!(mapped.read(mapped.tensors.len()).is_err());
    drop(mapped);
    drop(stream);

    let stream_res = run_crush(&CrushConfig {
        model_path: Some(checkpoint.clone()),
        output_dir: dir.path().join("out_stream"),
        ..Default::default()
    })
    .unwrap();
    // SAFETY: Private temp shard files are not modified during this call.
    let mmap_res = unsafe {
        run_crush_mmap(&CrushConfig {
            model_path: Some(checkpoint.clone()),
            output_dir: dir.path().join("out_mmap"),
            ..Default::default()
        })
    }
    .unwrap();

    assert_eq!(stream_res.tensor_count, mmap_res.tensor_count);
    assert_eq!(stream_res.total_params, mmap_res.total_params);
    assert_eq!(stream_res.baseline_size_kb, mmap_res.baseline_size_kb);
    assert_eq!(stream_res.recommended_variant, mmap_res.recommended_variant);
    assert_eq!(stream_res.compression_ratio, mmap_res.compression_ratio);

    for (va, vb) in stream_res.variants.iter().zip(&mmap_res.variants) {
        assert_eq!(va.variant, vb.variant);
        assert_eq!(va.size_kb, vb.size_kb);
        assert_eq!(va.cosine_sim, vb.cosine_sim);
        assert_eq!(va.sqnr_db, vb.sqnr_db);
        assert_eq!(va.rmse, vb.rmse);
        assert_eq!(va.max_abs_diff, vb.max_abs_diff);
        if va.variant != "fp32_baseline" {
            assert_eq!(
                fs::read(&va.artifact).unwrap(),
                fs::read(&vb.artifact).unwrap(),
                "{} artifact differed between streaming and mmap on sharded checkpoint",
                va.variant
            );
        }
    }

    let best = read_safetensors_with_metadata(Path::new(&mmap_res.best_artifact_path)).unwrap();
    assert_eq!(best.metadata.get("format").map(String::as_str), Some("pt"));
    assert_eq!(
        best.metadata.get("origin").map(String::as_str),
        Some("shard-1")
    );
    assert_eq!(best.metadata.get("extra").map(String::as_str), Some("kept"));
    assert_eq!(
        best.metadata.get("crushml_variant").map(String::as_str),
        Some(mmap_res.recommended_variant.as_str())
    );
    assert_eq!(
        best.metadata.get("crushml_version").map(String::as_str),
        Some(env!("CARGO_PKG_VERSION"))
    );
    assert!(best
        .tensors
        .iter()
        .any(|t| t.name == "embeddings.position_ids" && t.dtype == DType::I64));

    // Confirm mapped shard handles were released (Windows file locking).
    assert!(fs::remove_dir_all(&checkpoint).is_ok());
}

#[test]
fn test_cli_bench_json_and_validation() {
    let bin = env!("CARGO_BIN_EXE_crushml");

    let ok = Command::new(bin)
        .args(["bench", "--size-mb", "1", "--iters", "2", "--json"])
        .output()
        .expect("run crushml bench --json");
    assert!(
        ok.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let json: serde_json::Value =
        serde_json::from_slice(&ok.stdout).expect("valid bench JSON output");
    assert_eq!(json["size_mb"], 1);
    assert_eq!(json["iters"], 2);
    let variants: Vec<&str> = json["results"]
        .as_array()
        .expect("results array")
        .iter()
        .map(|r| r["variant"].as_str().expect("variant string"))
        .collect();
    assert_eq!(
        variants,
        vec!["fp16", "int8_tensor", "int8_channel", "int4_packed"]
    );
    for row in json["results"].as_array().unwrap() {
        assert!(row["encode_mb_s"].as_f64().unwrap() >= 0.0);
        assert!(row["encode_p50_ms"].as_f64().unwrap() >= 0.0);
        assert!(row["decode_mb_s"].as_f64().unwrap() >= 0.0);
        assert!(row["decode_p50_ms"].as_f64().unwrap() >= 0.0);
    }

    let bad_size = Command::new(bin)
        .args(["bench", "--size-mb", "0", "--iters", "2"])
        .output()
        .expect("run crushml bench --size-mb 0");
    assert_eq!(bad_size.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_size.stderr).contains("--size-mb"));

    let bad_iters = Command::new(bin)
        .args(["bench", "--size-mb", "1", "--iters", "0"])
        .output()
        .expect("run crushml bench --iters 0");
    assert_eq!(bad_iters.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_iters.stderr).contains("--iters"));
}

#[test]
fn test_int4_clip_search_reduces_mse_on_outliers() {
    let mut weights: Vec<f32> = (0..64).map(|i| (((i % 16) as f32) - 8.0) * 0.1).collect();
    // Inject single outliers per 32-element block so abs-max scaling is degraded.
    weights[0] = 3.2;
    weights[32] = -3.1;

    let base_q = quantize_int4_packed(&weights, 32);
    let base_r = dequantize_int4_packed(&base_q, 32);
    let clip_q = crushml::quantize::quantize_int4_packed_with_clip_search(&weights, 32, true);
    let clip_r = dequantize_int4_packed(&clip_q, 32);

    let base_rmse = rmse(&weights, &base_r).unwrap();
    let clip_rmse = rmse(&weights, &clip_r).unwrap();
    let clip_cos = cosine_similarity(&weights, &clip_r);
    assert!(
        clip_rmse <= base_rmse,
        "clip search RMSE ({clip_rmse}) must be <= abs-max RMSE ({base_rmse})"
    );
    assert!(
        clip_cos > 0.95,
        "clip search cosine similarity ({clip_cos}) must stay high"
    );
}

#[test]
fn test_fp8_bytes_decode_to_f32() {
    let tensor = |dtype: DType, raw: Vec<u8>| TensorData {
        name: "w".into(),
        dtype,
        shape: vec![raw.len()],
        raw,
    };

    // Zero, smallest subnormal, one, minus two, the largest value.
    let e4m3 = tensor(DType::F8E4M3, vec![0x00, 0x01, 0x38, 0xc0, 0x78, 0x7e]);
    assert_eq!(
        e4m3.to_f32().unwrap(),
        [0.0, 2f32.powi(-9), 1.0, -2.0, 256.0, 448.0]
    );
    let nan = tensor(DType::F8E4M3, vec![0x7f, 0xff]).to_f32().unwrap();
    assert!(nan.iter().all(|v| v.is_nan()));

    let e5m2 = tensor(DType::F8E5M2, vec![0x00, 0x01, 0x3c, 0xc0, 0x7b]);
    assert_eq!(
        e5m2.to_f32().unwrap(),
        [0.0, 2f32.powi(-16), 1.0, -2.0, 57344.0]
    );
    let special = tensor(DType::F8E5M2, vec![0x7c, 0xfc, 0x7e])
        .to_f32()
        .unwrap();
    assert_eq!(special[0], f32::INFINITY);
    assert_eq!(special[1], f32::NEG_INFINITY);
    assert!(special[2].is_nan());
}

#[test]
fn test_fp8_tensors_survive_a_file_roundtrip() {
    let dir = TempDir::new("crushml_fp8");
    let path = dir.path().join("fp8.safetensors");
    let tensors = [DType::F8E4M3, DType::F8E5M2].map(|dtype| TensorData {
        name: dtype.as_str().into(),
        dtype,
        shape: vec![2, 2],
        raw: vec![0x00, 0x38, 0xbc, 0x7b],
    });
    write_safetensors(&path, &tensors, None).unwrap();

    let read = read_safetensors(&path).unwrap();
    assert_eq!(read.len(), 2);
    for (got, want) in read.iter().zip(&tensors) {
        assert_eq!(got.dtype, want.dtype);
        assert_eq!(got.raw, want.raw);
        assert!(!got.dtype.is_float());
    }
}

#[test]
fn bundle_regenerates_snippets_from_a_saved_report() {
    let dir = TempDir::new("crushml_bundle");
    let result = run_crush(&CrushConfig {
        demo: true,
        output_dir: dir.path().to_owned(),
        ..Default::default()
    })
    .unwrap();
    let out = dir.path().join("snippets");
    let bundle = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_crushml"))
            .arg("bundle")
            .arg(&result.results_path)
            .arg("-o")
            .arg(&out)
            .args(args)
            .output()
            .unwrap()
    };

    let original = fs::read_to_string(&result.results_path).unwrap();
    let mut moved = result.clone();
    moved.variants[0].artifact = "bad\"name.safetensors".into();
    fs::write(&result.results_path, serde_json::to_vec(&moved).unwrap()).unwrap();
    assert!(!bundle(&["--variant", &moved.variants[0].variant])
        .status
        .success());
    assert!(!out.exists());
    fs::write(&result.results_path, original).unwrap();

    let invalid = bundle(&["--variant", "absent"]);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("absent"));
    assert!(!out.exists());

    for (lang, filename) in [
        ("rs", "model_fp16.safetensors"),
        ("py", "model_fp16.safetensors"),
        ("ts", "model_fp16.onnx"),
    ] {
        let output = bundle(&["--variant", "fp16", "--lang", lang]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let snippet = fs::read_to_string(out.join(format!("infer.{lang}"))).unwrap();
        assert!(snippet.contains(filename));
        assert!(!snippet.contains(dir.path().to_str().unwrap()));
    }
    fs::write(out.join("infer.py"), "keep me").unwrap();
    assert!(!bundle(&[]).status.success());
    assert_eq!(fs::read_to_string(out.join("infer.py")).unwrap(), "keep me");

    let defaults = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .current_dir(dir.path())
        .arg("bundle")
        .arg(&result.results_path)
        .output()
        .unwrap();
    assert!(
        defaults.status.success(),
        "{}",
        String::from_utf8_lossy(&defaults.stderr)
    );
    for name in ["infer.rs", "infer.py", "infer.ts"] {
        let snippet = fs::read_to_string(dir.path().join(name)).unwrap();
        let stem = Path::new(&result.best_artifact_path)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap();
        assert!(snippet.contains(stem));
    }
}

fn bundle_cli(results: &Path, out: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("bundle")
        .arg(results)
        .arg("-o")
        .arg(out)
        .args(args)
        .output()
        .unwrap()
}

/// File names in `dir`, sorted. Catches partial output and leftover temporary files.
fn file_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

const SNIPPETS: [&str; 3] = ["infer.py", "infer.rs", "infer.ts"];

fn demo_results(dir: &Path) -> PathBuf {
    run_crush(&CrushConfig {
        demo: true,
        output_dir: dir.to_owned(),
        ..Default::default()
    })
    .unwrap()
    .results_path
    .into()
}

#[test]
fn bundle_refuses_existing_targets_without_partial_output() {
    let dir = TempDir::new("crushml_bundle_refuse");
    let results = demo_results(dir.path());

    for existing in SNIPPETS {
        let out = dir.path().join(existing.replace('.', "_"));
        fs::create_dir(&out).unwrap();
        fs::write(out.join(existing), "keep me").unwrap();

        let output = bundle_cli(&results, &out, &[]);
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(existing), "{stderr}");
        assert!(stderr.contains("--overwrite"), "{stderr}");
        assert_eq!(fs::read_to_string(out.join(existing)).unwrap(), "keep me");
        assert_eq!(file_names(&out), [existing]);
    }
}

#[test]
fn bundle_overwrite_replaces_only_the_selected_snippets() {
    let dir = TempDir::new("crushml_bundle_overwrite");
    let results = demo_results(dir.path());
    let fresh = dir.path().join("fresh");
    let stale = dir.path().join("stale");

    // A missing output directory is created as usual.
    let output = bundle_cli(&results, &fresh, &["--overwrite"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(file_names(&fresh), SNIPPETS);

    // Longer than any snippet, so writing in place would leave a stale tail.
    let old = "stale\n".repeat(10_000);
    fs::create_dir(&stale).unwrap();
    for name in SNIPPETS {
        fs::write(stale.join(name), &old).unwrap();
    }
    fs::write(stale.join("notes.txt"), "unrelated").unwrap();
    let all_names = ["infer.py", "infer.rs", "infer.ts", "notes.txt"];
    let read = |dir: &Path, name: &str| fs::read_to_string(dir.join(name)).unwrap();

    let output = bundle_cli(&results, &stale, &["--overwrite", "--lang", "py"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(read(&stale, "infer.py"), read(&fresh, "infer.py"));
    assert_eq!(read(&stale, "infer.rs"), old);
    assert_eq!(read(&stale, "infer.ts"), old);
    assert_eq!(read(&stale, "notes.txt"), "unrelated");
    assert_eq!(file_names(&stale), all_names);

    let output = bundle_cli(&results, &stale, &["--overwrite"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for name in SNIPPETS {
        assert_eq!(read(&stale, name), read(&fresh, name));
    }
    assert_eq!(read(&stale, "notes.txt"), "unrelated");
    assert_eq!(file_names(&stale), all_names);
}

#[test]
fn bundle_overwrite_refuses_a_directory_target_before_writing() {
    let dir = TempDir::new("crushml_bundle_dir_target");
    let results = demo_results(dir.path());
    let out = dir.path().join("snippets");
    // `infer.ts` is the second target, after one that could be replaced.
    fs::create_dir_all(out.join("infer.ts")).unwrap();
    fs::write(out.join("infer.rs"), "keep me").unwrap();

    let output = bundle_cli(&results, &out, &["--overwrite"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("not a writable regular file"), "{stderr}");
    assert_eq!(fs::read_to_string(out.join("infer.rs")).unwrap(), "keep me");
    assert!(out.join("infer.ts").is_dir());
    assert_eq!(file_names(&out), ["infer.rs", "infer.ts"]);
}

#[test]
fn bundle_overwrite_refuses_a_read_only_target_before_writing() {
    let dir = TempDir::new("crushml_bundle_read_only");
    let results = demo_results(dir.path());
    let out = dir.path().join("snippets");
    fs::create_dir(&out).unwrap();
    for name in SNIPPETS {
        fs::write(out.join(name), "keep me").unwrap();
    }
    // `infer.ts` is the second target, after one that could be replaced.
    let locked = out.join("infer.ts");
    let writable = fs::metadata(&locked).unwrap().permissions();
    let mut read_only = writable.clone();
    read_only.set_readonly(true);
    fs::set_permissions(&locked, read_only).unwrap();

    let output = bundle_cli(&results, &out, &["--overwrite"]);
    fs::set_permissions(&locked, writable).unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("infer.ts"), "{stderr}");
    for name in SNIPPETS {
        assert_eq!(fs::read_to_string(out.join(name)).unwrap(), "keep me");
    }
    assert_eq!(file_names(&out), SNIPPETS);
}

#[cfg(unix)]
#[test]
fn bundle_refuses_a_symlink_target_before_writing() {
    let dir = TempDir::new("crushml_bundle_symlink");
    let results = demo_results(dir.path());
    let out = dir.path().join("snippets");
    let missing = dir.path().join("missing");
    fs::create_dir(&out).unwrap();
    // `infer.py` is the last target, and the link is dangling.
    std::os::unix::fs::symlink(&missing, out.join("infer.py")).unwrap();

    for args in [&[][..], &["--overwrite"][..]] {
        let output = bundle_cli(&results, &out, args);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("infer.py"));
        assert_eq!(file_names(&out), ["infer.py"]);
        assert!(!missing.exists());
    }
}

fn quantize_cli(input: &Path, precision: &str, output: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("quantize")
        .arg(input)
        .args(["--precision", precision, "-o"])
        .arg(output)
        .output()
        .expect("run crushml quantize")
}

#[test]
fn test_cli_quantize_matches_the_run_sweep() {
    let dir = TempDir::new("crushml_quantize");
    let model = dir.path().join("model.safetensors");
    let ramp = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 0.37).sin() * 0.2).collect() };
    let ids = TensorData {
        name: "ids".into(),
        dtype: DType::I64,
        shape: vec![3],
        raw: (0..24).collect(),
    };
    let mask = TensorData {
        name: "mask".into(),
        dtype: DType::BOOL,
        shape: vec![5],
        raw: vec![1, 0, 1, 1, 0],
    };
    let metadata = std::collections::BTreeMap::from([("format".to_string(), "pt".to_string())]);
    write_safetensors(
        &model,
        &[
            ids.clone(),
            TensorData::from_f32("a.weight", vec![5, 71], &ramp(355)),
            mask.clone(),
            TensorData::from_f32("a.bias", vec![5], &ramp(5)),
        ],
        Some(metadata),
    )
    .unwrap();
    let sweep = run_crush(&CrushConfig {
        model_path: Some(model.clone()),
        output_dir: dir.path().join("sweep"),
        ..CrushConfig::default()
    })
    .unwrap();

    for (precision, dtype) in [
        ("fp16", DType::F16),
        ("int8_tensor", DType::I8),
        ("int8_channel", DType::I8),
        ("int4_packed", DType::U8),
    ] {
        let output = dir.path().join(format!("{precision}.safetensors"));
        let result = quantize_cli(&model, precision, &output);
        assert!(
            result.status.success(),
            "{precision}: {}",
            String::from_utf8_lossy(&result.stderr)
        );

        let file = read_safetensors_with_metadata(&output).unwrap();
        assert_eq!(file.metadata["format"], "pt");
        assert_eq!(file.metadata["crushml_variant"], precision);
        let tensor = |name: &str| file.tensors.iter().find(|t| t.name == name).unwrap();
        assert_eq!(tensor("a.weight").dtype, dtype, "{precision}");
        for original in [&ids, &mask] {
            let copy = tensor(&original.name);
            assert_eq!(copy.dtype, original.dtype, "{precision}");
            assert_eq!(copy.shape, original.shape, "{precision}");
            assert_eq!(copy.raw, original.raw, "{precision}");
        }

        let swept = Path::new(&sweep.output_dir).join(format!("model_{precision}.safetensors"));
        assert!(
            fs::read(&output).unwrap() == fs::read(swept).unwrap(),
            "{precision} differs from crushml run"
        );

        // `crushml dequant` restores the original shapes, INT4 included.
        let restored = dir.path().join(format!("{precision}_f32.safetensors"));
        crushml::dequant::dequantize_safetensors(&output, &restored, 32).unwrap();
        let restored = read_safetensors(&restored).unwrap();
        let weight = restored.iter().find(|t| t.name == "a.weight").unwrap();
        assert_eq!((&weight.dtype, &weight.shape), (&DType::F32, &vec![5, 71]));
    }
}

#[test]
fn test_cli_quantize_refuses_bad_input_and_existing_output() {
    let dir = TempDir::new("crushml_quantize_errors");
    let model = dir.path().join("model.safetensors");
    write_safetensors(
        &model,
        &[TensorData::from_f32("w", vec![2], &[0.5, -0.5])],
        None,
    )
    .unwrap();
    let before = fs::read(&model).unwrap();

    // The input itself is an existing file, so it is safe too.
    let result = quantize_cli(&model, "fp16", &model);
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("Failed to write"));
    assert!(fs::read(&model).unwrap() == before);

    let output = dir.path().join("out.safetensors");
    let result = quantize_cli(&model, "int2", &output);
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("int8_channel"));

    let result = quantize_cli(&dir.path().join("missing.safetensors"), "fp16", &output);
    assert_eq!(result.status.code(), Some(1));

    let ids = dir.path().join("ids.safetensors");
    write_safetensors(
        &ids,
        &[TensorData {
            name: "ids".into(),
            dtype: DType::I64,
            shape: vec![1],
            raw: vec![0; 8],
        }],
        None,
    )
    .unwrap();
    let result = quantize_cli(&ids, "fp16", &output);
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("no floating-point"));
    assert!(!output.exists());
}

fn write_raw_safetensors(path: &Path, header_json: &str, payload: &[u8]) {
    let header = header_json.as_bytes();
    let mut bytes = Vec::with_capacity(8 + header.len() + payload.len());
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(payload);
    fs::write(path, bytes).unwrap();
}

#[test]
fn test_safetensors_rejects_mismatched_shape_bytes_and_overflow() {
    let dir = TempDir::new("crushml_bad_shapes");
    let mismatch = dir.path().join("mismatch.safetensors");
    write_raw_safetensors(
        &mismatch,
        r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8]}}"#,
        &[0u8; 8],
    );
    let stream_err = SafetensorsReader::open(&mismatch).err().unwrap();
    // SAFETY: Private test file is not modified while opening the mmap.
    let mmap_err = unsafe { SafetensorsReader::open_mmap(&mismatch) }
        .err()
        .unwrap();
    assert_eq!(stream_err, mmap_err);
    assert!(stream_err.contains("Shape byte count mismatch"));
    assert!(stream_err.contains("expects 16 bytes"));
    assert!(stream_err.contains("got 8 bytes"));

    let overflow = dir.path().join("overflow.safetensors");
    let overflow_header = format!(
        r#"{{"w":{{"dtype":"F32","shape":[{},2],"data_offsets":[0,8]}}}}"#,
        usize::MAX
    );
    write_raw_safetensors(&overflow, &overflow_header, &[0u8; 8]);
    let stream_err = SafetensorsReader::open(&overflow).err().unwrap();
    // SAFETY: Private test file is not modified while opening the mmap.
    let mmap_err = unsafe { SafetensorsReader::open_mmap(&overflow) }
        .err()
        .unwrap();
    assert_eq!(stream_err, mmap_err);
    assert!(stream_err.contains("overflow"));
}

#[test]
fn test_safetensors_rejects_overlapping_offsets_and_allows_adjacent_empty() {
    let dir = TempDir::new("crushml_overlaps");
    let cases = [
        (
            "partial.safetensors",
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
        ),
        (
            "identical.safetensors",
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        ),
        (
            "nested.safetensors",
            r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
        ),
    ];

    for (name, header) in cases {
        let path = dir.path().join(name);
        write_raw_safetensors(&path, header, &[0u8; 16]);
        let stream_err = SafetensorsReader::open(&path).err().unwrap();
        // SAFETY: Private test file is not modified while opening the mmap.
        let mmap_err = unsafe { SafetensorsReader::open_mmap(&path) }
            .err()
            .unwrap();
        assert_eq!(stream_err, mmap_err, "mismatch on {name}");
        assert!(
            stream_err.contains("Overlapping data_offsets"),
            "unexpected error on {name}: {stream_err}"
        );
    }

    let valid = dir.path().join("adjacent_and_empty.safetensors");
    write_raw_safetensors(
        &valid,
        r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"empty":{"dtype":"F32","shape":[0,4],"data_offsets":[8,8]},"scalar":{"dtype":"F32","shape":[],"data_offsets":[8,12]}}"#,
        &[0u8; 12],
    );
    let stream = SafetensorsReader::open(&valid).unwrap();
    // SAFETY: Private test file is not modified while opening the mmap.
    let mmap = unsafe { SafetensorsReader::open_mmap(&valid) }.unwrap();
    assert_eq!(stream.tensors.len(), 3);
    assert_eq!(mmap.tensors.len(), 3);
}

fn footprint_fixture() -> Vec<TensorData> {
    let tensor = |name: &str, dtype, raw: Vec<u8>, shape| TensorData {
        name: name.into(),
        dtype,
        shape,
        raw,
    };
    vec![
        TensorData::from_f32("a_odd", vec![3, 11], &[0.5; 33]),
        TensorData::from_f32("b_empty_matrix", vec![2, 0], &[]),
        TensorData::from_f32("c_zero_rows", vec![0, 3], &[]),
        TensorData::from_f32("d_scalar", vec![], &[1.0]),
        tensor(
            "e_f64",
            DType::F64,
            [0.5_f64; 5].iter().flat_map(|v| v.to_le_bytes()).collect(),
            vec![5],
        ),
        tensor("f_half", DType::F16, vec![0; 134], vec![67]),
        tensor("g_bfloat", DType::BF16, vec![0; 4], vec![2]),
        // A passthrough name ending in .scale is not a generated quantization scale.
        tensor("h_passthrough.scale", DType::I32, vec![0; 8], vec![2]),
        tensor("i_fp8", DType::F8E4M3, vec![0x7e, 0x01, 0x00], vec![3]),
        tensor("j_fp8", DType::F8E5M2, vec![0x7b, 0x00], vec![2]),
    ]
}

#[test]
fn test_estimate_sweep_footprint_matches_single_and_sharded_artifacts() {
    let dir = TempDir::new("crushml_estimate");
    let model = dir.path().join("model.safetensors");
    let tensors = footprint_fixture();
    let mut metadata = std::collections::BTreeMap::new();
    metadata.insert("fixture".into(), r#"header "padding" test"#.into());
    write_safetensors(&model, &tensors, Some(metadata)).unwrap();
    let checkpoint = write_sharded(
        dir.path(),
        &[
            (SHARD_1, tensors[..5].to_vec()),
            (SHARD_2, tensors[5..].to_vec()),
        ],
    );
    for (label, input, block_size) in [("single", model, 8), ("sharded", checkpoint.clone(), 32)] {
        let estimated = estimate_sweep_footprint(&input, block_size).unwrap();
        if label == "sharded" {
            assert_eq!(
                estimated,
                estimate_sweep_footprint(
                    &checkpoint.join("model.safetensors.index.json"),
                    block_size
                )
                .unwrap()
            );
        }
        assert_eq!(estimated.input_payload_bytes, 327);
        assert_eq!(estimated.largest_input_tensor_bytes, 134);
        // 67 F16 values expand to a single 268-byte decoded F32 buffer.
        assert_eq!(estimated.largest_streaming_buffer_bytes, 268);
        assert_eq!(estimated.int4_block_size, block_size);
        assert_eq!(estimated.variants.len(), 4);
        // Hand-computed from 108 float elements (7 tensors) and 13 passthrough bytes.
        // INT8 row scales: 3 + 2 + 1 + 1 + 1 + 1 + 1 = 10.
        // INT4 packed data: 17 + 0 + 0 + 1 + 3 + 34 + 1 = 56.
        let int4_scales = if block_size == 8 { 68 } else { 32 };
        let expected = [
            ("fp16", 229, 0),
            ("int8_tensor", 121, 28),
            ("int8_channel", 121, 40),
            ("int4_packed", 69, int4_scales),
        ];
        let result = run_crush(&CrushConfig {
            model_path: Some(input),
            output_dir: dir.path().join(label),
            int4_block_size: block_size,
            ..Default::default()
        })
        .unwrap();
        let saved: CrushResult =
            serde_json::from_slice(&fs::read(&result.results_path).unwrap()).unwrap();
        let mut actual_total = 0;
        for (plan, (name, payload, scales)) in estimated.variants.iter().zip(expected) {
            assert_eq!(plan.variant, name);
            assert_eq!(plan.payload_bytes, payload);
            assert_eq!(plan.scale_bytes, scales);
            assert_eq!(
                plan.estimated_size_bytes,
                payload + scales + plan.header_bytes
            );
            let variant = saved.variants.iter().find(|v| v.variant == name).unwrap();
            let artifact = Path::new(&variant.artifact);
            let bytes = fs::read(artifact).unwrap();
            let header_size = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap());
            assert_eq!(plan.header_bytes, header_size);
            assert_eq!(plan.estimated_size_bytes, bytes.len() as u64);
            let actual_payload: u64 = read_safetensors(artifact)
                .unwrap()
                .iter()
                .map(|t| t.raw.len() as u64)
                .sum();
            assert_eq!(actual_payload, payload + scales);
            // results.json reports sizes rounded to 0.01 KiB (<= 0.005 KiB error).
            assert!(
                (variant.size_kb - plan.estimated_size_bytes as f64 / 1024.0).abs() <= 0.005001
            );
            actual_total += bytes.len() as u64;
        }
        assert_eq!(estimated.estimated_total_output_bytes, actual_total);
    }
}

#[test]
fn test_cli_inspect_estimate_json_text_and_validation() {
    let dir = TempDir::new("crushml_cli_estimate");
    let model = dir.path().join("model.safetensors");
    write_safetensors(&model, &footprint_fixture(), None).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_crushml"))
            .arg("inspect")
            .arg(&model)
            .args(args)
            .output()
            .unwrap()
    };
    let plain = run(&["--json", "--top", "0"]);
    assert!(plain.status.success());
    let plain: serde_json::Value = serde_json::from_slice(&plain.stdout).unwrap();
    assert!(plain.get("estimate").is_none());
    let out = run(&["--estimate", "--json", "--block-size", "8", "--top", "0"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let e = report.as_object_mut().unwrap().remove("estimate").unwrap();
    assert_eq!(report, plain);
    assert_eq!(
        e,
        serde_json::to_value(estimate_sweep_footprint(&model, 8).unwrap()).unwrap()
    );
    let text = run(&["--estimate"]);
    assert!(text.status.success());
    let text = String::from_utf8(text.stdout).unwrap();
    for label in [
        "Default sweep footprint",
        "INT4 block size 32",
        "fp16",
        "int8_tensor",
        "int8_channel",
        "int4_packed",
        "not peak process memory",
    ] {
        assert!(text.contains(label), "missing {label}");
    }
    // The fixture has empty tensors, so --strict still reports failure, but
    // --estimate remains header-only and neither estimate nor strict changes default.
    let strict = run(&["--strict", "--json"]);
    assert_eq!(strict.status.code(), Some(1));
    let strict: serde_json::Value = serde_json::from_slice(&strict.stdout).unwrap();
    assert_eq!(strict["health"]["empty_tensor_count"], 2);
    assert!(strict.get("estimate").is_none());
    assert_eq!(run(&["--strict", "--estimate"]).status.code(), Some(2));
    assert_eq!(run(&["--block-size", "8"]).status.code(), Some(2));
    let invalid = run(&["--estimate", "--block-size", "12"]);
    assert_eq!(invalid.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("power of two"));
    assert!(estimate_sweep_footprint(&model, 0).is_err());
}

#[test]
fn test_estimate_sweep_footprint_rejects_scale_size_overflow() {
    let dir = TempDir::new("crushml_estimate_overflow");
    let model = dir.path().join("model.safetensors");
    // Header declares a legal zero-element matrix but its per-channel scale
    // count cannot be multiplied by four without overflowing usize.
    write_safetensors(
        &model,
        &[TensorData::from_f32("empty", vec![usize::MAX / 2, 0], &[])],
        None,
    )
    .unwrap();
    let error = estimate_sweep_footprint(&model, 32).unwrap_err();
    assert!(error.contains("Output size overflow"), "{error}");
}

#[test]
fn test_cli_inspect_strict_clean_keeps_summary_and_native_finite_values() {
    let dir = TempDir::new("crushml_inspect_strict_clean");
    let model = dir.path().join("clean.safetensors");
    let tensor = |name: &str, dtype, raw: Vec<u8>, shape| TensorData {
        name: name.into(),
        dtype,
        shape,
        raw,
    };
    let tensors = [
        TensorData::from_f32("scalar", vec![], &[0.0]),
        tensor(
            "f64",
            DType::F64,
            [f64::MAX, -f64::MAX]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            vec![2],
        ),
        tensor(
            "f16",
            DType::F16,
            [0x7bff_u16, 0xfbff, 1]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            vec![3],
        ),
        tensor(
            "bf16",
            DType::BF16,
            [0x7f7f_u16, 0xff7f, 1]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            vec![3],
        ),
        tensor("e4m3", DType::F8E4M3, vec![0x7e, 0xfe, 0x78, 0], vec![4]),
        tensor("e5m2", DType::F8E5M2, vec![0x7b, 0xfb, 1, 0], vec![4]),
        // These integer bytes resemble IEEE NaN/Inf but must not be interpreted as floats.
        tensor(
            "integer",
            DType::U32,
            [0x7fc0_0000_u32, 0x7f80_0000]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            vec![2],
        ),
        tensor("boolean", DType::BOOL, vec![1, 0], vec![2]),
    ];
    write_safetensors(&model, &tensors, None).unwrap();
    let run = |strict: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_crushml"));
        cmd.arg("inspect").arg(&model).arg("--json");
        if strict {
            cmd.arg("--strict");
        }
        cmd.output().unwrap()
    };
    let default = run(false);
    assert!(default.status.success());
    let default: serde_json::Value = serde_json::from_slice(&default.stdout).unwrap();
    assert!(default.get("health").is_none());
    let strict = run(true);
    assert!(
        strict.status.success(),
        "{}",
        String::from_utf8_lossy(&strict.stderr)
    );
    assert!(strict.stderr.is_empty());
    let mut strict: serde_json::Value = serde_json::from_slice(&strict.stdout).unwrap();
    let health = strict.as_object_mut().unwrap().remove("health").unwrap();
    assert_eq!(strict, default);
    assert_eq!(
        health,
        serde_json::json!({"passed": true, "nan_count": 0, "inf_count": 0, "empty_tensor_count": 0, "offending_tensors": []})
    );
}

#[test]
fn test_cli_inspect_strict_reports_all_dtypes_and_empty_tensors_before_exit() {
    let dir = TempDir::new("crushml_inspect_strict_dirty");
    let model = dir.path().join("dirty.safetensors");
    let tensor = |name: &str, dtype, raw: Vec<u8>, shape| TensorData {
        name: name.into(),
        dtype,
        shape,
        raw,
    };
    // Each encoding is deliberately constructed directly, including NaN signs and
    // FP8 E4M3's maximum finite values (0x7e/0xfe) and E5M2's true infinities.
    let tensors = [
        tensor(
            "bad_f64",
            DType::F64,
            [f64::MAX, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            vec![4],
        ),
        tensor(
            "bad_f32",
            DType::F32,
            [0x3f80_0000_u32, 0x7fc0_0000, 0xff80_0001, 0x7f80_0000]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            vec![4],
        ),
        tensor(
            "bad_f16",
            DType::F16,
            [0x7bff_u16, 0x7c00, 0xfc00, 0x7e00]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            vec![4],
        ),
        tensor(
            "bad_bf16",
            DType::BF16,
            [0x7f7f_u16, 0x7f80, 0xff80, 0x7f81]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            vec![4],
        ),
        tensor(
            "bad_e4m3",
            DType::F8E4M3,
            vec![0x7e, 0xfe, 0x7f, 0xff, 0x78],
            vec![5],
        ),
        tensor(
            "bad_e5m2",
            DType::F8E5M2,
            vec![0x7b, 0xfb, 0x7c, 0xfc, 0x7d, 0xff],
            vec![6],
        ),
        TensorData::from_f32("empty_float", vec![2, 0, 3], &[]),
        tensor("empty_int", DType::I64, vec![], vec![0]),
        tensor("clean_int", DType::U8, vec![0xff, 0x7f], vec![2]),
        TensorData::from_f32("clean_scalar", vec![], &[1.0]),
    ];
    write_safetensors(&model, &tensors, None).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_crushml"))
            .arg("inspect")
            .arg(&model)
            .args(args)
            .output()
            .unwrap()
    };
    let default = run(&["--json"]);
    assert!(default.status.success());
    assert!(serde_json::from_slice::<serde_json::Value>(&default.stdout)
        .unwrap()
        .get("health")
        .is_none());
    let strict = run(&["--strict", "--json", "--top", "0", "--sort", "name"]);
    assert_eq!(strict.status.code(), Some(1));
    let report: serde_json::Value =
        serde_json::from_slice(&strict.stdout).expect("complete JSON on failed check");
    assert_eq!(report["tensor_count"], 10);
    assert_eq!(report["top_tensors"], serde_json::json!([]));
    let health = &report["health"];
    assert_eq!(health["passed"], false);
    assert_eq!(health["nan_count"], 9);
    assert_eq!(health["inf_count"], 9);
    assert_eq!(health["empty_tensor_count"], 2);
    let expected = serde_json::json!([
        {"name":"bad_bf16","dtype":"BF16","nan_count":1,"inf_count":2,"empty":false},
        {"name":"bad_e4m3","dtype":"F8_E4M3","nan_count":2,"inf_count":0,"empty":false},
        {"name":"bad_e5m2","dtype":"F8_E5M2","nan_count":2,"inf_count":2,"empty":false},
        {"name":"bad_f16","dtype":"F16","nan_count":1,"inf_count":2,"empty":false},
        {"name":"bad_f32","dtype":"F32","nan_count":2,"inf_count":1,"empty":false},
        {"name":"bad_f64","dtype":"F64","nan_count":1,"inf_count":2,"empty":false},
        {"name":"empty_float","dtype":"F32","nan_count":0,"inf_count":0,"empty":true},
        {"name":"empty_int","dtype":"I64","nan_count":0,"inf_count":0,"empty":true}
    ]);
    assert_eq!(health["offending_tensors"], expected);
    let text = run(&["--strict", "--top", "0"]);
    assert_eq!(text.status.code(), Some(1));
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains("Strict health check: FAIL"));
    assert!(text.contains("NaN: 9 | Inf: 9 | Empty tensors: 2 | Offending tensors: 8"));
    assert!(text.contains("bad_e4m3"));
    assert!(text.contains("empty_int"));
}

#[test]
fn test_cli_inspect_strict_fails_for_each_problem_independently() {
    let dir = TempDir::new("crushml_inspect_strict_individual");
    for (name, values, shape, nan_count, inf_count, empty_count) in [
        ("nan", vec![f32::NAN], vec![1], 1, 0, 0),
        ("inf", vec![f32::NEG_INFINITY], vec![1], 0, 1, 0),
        ("empty", vec![], vec![0], 0, 0, 1),
    ] {
        let model = dir.path().join(format!("{name}.safetensors"));
        write_safetensors(&model, &[TensorData::from_f32(name, shape, &values)], None).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .arg("inspect")
            .arg(model)
            .args(["--strict", "--json"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report["health"]["passed"], false);
        assert_eq!(report["health"]["nan_count"], nan_count);
        assert_eq!(report["health"]["inf_count"], inf_count);
        assert_eq!(report["health"]["empty_tensor_count"], empty_count);
    }
}

#[test]
fn test_cli_inspect_strict_scans_all_shards_and_chunk_boundaries() {
    let dir = TempDir::new("crushml_inspect_strict_shards");
    // F64 with a NaN at the end of a 64 KiB chunk and an infinity after it.
    let mut values = vec![f64::MAX; 8194];
    values[8191] = f64::NAN;
    values[8192] = f64::NEG_INFINITY;
    let large = TensorData {
        name: "large".into(),
        dtype: DType::F64,
        shape: vec![values.len()],
        raw: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    let shards = [
        (SHARD_1, vec![large]),
        (
            SHARD_2,
            vec![
                TensorData::from_f32("other", vec![1], &[f32::INFINITY]),
                TensorData::from_f32("empty", vec![0], &[]),
            ],
        ),
    ];
    let checkpoint = write_sharded(dir.path(), &shards);
    for path in [
        checkpoint.clone(),
        checkpoint.join("model.safetensors.index.json"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .arg("inspect")
            .arg(path)
            .args(["--strict", "--json", "--top", "1"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report["tensor_count"], 3);
        let health = &report["health"];
        assert_eq!(health["nan_count"], 1);
        assert_eq!(health["inf_count"], 2);
        assert_eq!(health["empty_tensor_count"], 1);
        assert_eq!(health["offending_tensors"].as_array().unwrap().len(), 3);
        assert_eq!(health["offending_tensors"][1]["name"], "large");
        assert_eq!(health["offending_tensors"][1]["nan_count"], 1);
        assert_eq!(health["offending_tensors"][1]["inf_count"], 1);
    }
}

#[test]
fn test_cli_inspect_json_text_and_errors() {
    let dir = TempDir::new("crushml_cli_inspect");
    let model = dir.path().join("model.safetensors");
    let tensors = [
        TensorData::from_f32("big_f32", vec![4, 8], &[0.5; 32]), // 128 B
        TensorData {
            name: "mid_bf16".into(),
            dtype: DType::BF16,
            shape: vec![4, 6],
            raw: vec![0u8; 48], // 48 B
        },
        TensorData {
            name: "mid_i64".into(),
            dtype: DType::I64,
            shape: vec![5],
            raw: vec![0u8; 40], // 40 B
        },
        TensorData {
            name: "f16_a".into(),
            dtype: DType::F16,
            shape: vec![16],
            raw: vec![0u8; 32], // 32 B
        },
        TensorData::from_f32("f32_b", vec![7], &[1.0; 7]), // 28 B
        TensorData::from_f32("f32_c", vec![6], &[1.0; 6]), // 24 B
        TensorData::from_f32("f32_d", vec![5], &[1.0; 5]), // 20 B
        TensorData::from_f32("f32_e", vec![4], &[1.0; 4]), // 16 B
        TensorData::from_f32("f32_f", vec![3], &[1.0; 3]), // 12 B
        TensorData::from_f32("f32_g", vec![2], &[1.0; 2]), // 8 B
        TensorData::from_f32("tiny_scalar", vec![], &[1.0]), // 4 B
        TensorData::from_f32("empty_tensor", vec![0], &[]), // 0 B
    ];
    write_safetensors(&model, &tensors, None).unwrap();

    let bin = env!("CARGO_BIN_EXE_crushml");
    let json_out = Command::new(bin)
        .args(["inspect"])
        .arg(&model)
        .arg("--json")
        .output()
        .expect("run crushml inspect --json");
    assert!(
        json_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    assert!(json_out.stderr.is_empty());

    let summary: serde_json::Value =
        serde_json::from_slice(&json_out.stdout).expect("stdout must contain valid JSON");
    assert_eq!(summary["tensor_count"], 12);
    assert_eq!(
        summary["total_params"],
        32 + 24 + 5 + 16 + 7 + 6 + 5 + 4 + 3 + 2 + 1
    );
    assert_eq!(
        summary["total_bytes"],
        128 + 48 + 40 + 32 + 28 + 24 + 20 + 16 + 12 + 8 + 4
    );

    let dtypes = summary["dtype_totals"].as_array().unwrap();
    assert_eq!(dtypes.len(), 4);
    assert_eq!(dtypes[0]["dtype"], "F32");
    assert_eq!(dtypes[0]["tensor_count"], 9);
    assert_eq!(dtypes[0]["bytes"], 128 + 28 + 24 + 20 + 16 + 12 + 8 + 4);
    assert_eq!(dtypes[1]["dtype"], "BF16");
    assert_eq!(dtypes[1]["tensor_count"], 1);
    assert_eq!(dtypes[1]["bytes"], 48);
    assert_eq!(dtypes[2]["dtype"], "I64");
    assert_eq!(dtypes[2]["tensor_count"], 1);
    assert_eq!(dtypes[2]["bytes"], 40);
    assert_eq!(dtypes[3]["dtype"], "F16");
    assert_eq!(dtypes[3]["tensor_count"], 1);
    assert_eq!(dtypes[3]["bytes"], 32);

    let top = summary["top_tensors"].as_array().unwrap();
    assert_eq!(top.len(), 10);
    assert_eq!(top[0]["name"], "big_f32");
    assert_eq!(top[0]["shape"], serde_json::json!([4, 8]));
    assert_eq!(top[0]["bytes"], 128);
    assert_eq!(top[9]["name"], "f32_g");
    assert_eq!(top[9]["bytes"], 8);
    for pair in top.windows(2) {
        assert!(pair[0]["bytes"].as_u64().unwrap() >= pair[1]["bytes"].as_u64().unwrap());
    }

    let text_out = Command::new(bin)
        .args(["inspect"])
        .arg(&model)
        .output()
        .expect("run crushml inspect");
    assert!(
        text_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let stdout = String::from_utf8(text_out.stdout).unwrap();
    assert!(stdout.contains("Tensors: 12"));
    assert!(stdout.contains("By dtype:"));
    for expected in [
        "F32", "BF16", "I64", "F16", "big_f32", "mid_bf16", "mid_i64",
    ] {
        assert!(
            stdout.contains(expected),
            "missing {expected} in:\n{stdout}"
        );
    }
    assert!(!stdout.contains("tiny_scalar"));
    assert!(!stdout.contains("empty_tensor"));

    let empty = dir.path().join("empty.safetensors");
    write_safetensors(&empty, &[], None).unwrap();
    let empty_out = Command::new(bin)
        .args(["inspect"])
        .arg(&empty)
        .arg("--json")
        .output()
        .expect("run crushml inspect on empty checkpoint");
    assert!(empty_out.status.success());
    let empty_json: serde_json::Value = serde_json::from_slice(&empty_out.stdout).unwrap();
    assert_eq!(empty_json["tensor_count"], 0);
    assert_eq!(empty_json["total_params"], 0);
    assert_eq!(empty_json["total_bytes"], 0);
    assert_eq!(empty_json["dtype_totals"], serde_json::json!([]));
    assert_eq!(empty_json["top_tensors"], serde_json::json!([]));

    let missing = Command::new(bin)
        .args(["inspect"])
        .arg(dir.path().join("does_not_exist.safetensors"))
        .output()
        .expect("run crushml inspect on missing file");
    assert!(!missing.status.success());
    assert!(!missing.stderr.is_empty());

    let bad = dir.path().join("bad.safetensors");
    write_raw_safetensors(
        &bad,
        r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    let bad_out = Command::new(bin)
        .args(["inspect"])
        .arg(&bad)
        .output()
        .expect("run crushml inspect on malformed file");
    assert!(!bad_out.status.success());
    assert!(String::from_utf8_lossy(&bad_out.stderr).contains("Shape byte count mismatch"));
}

#[test]
fn test_report_md_dtype_breakdown_and_top_5_single_file() {
    let dir = TempDir::new("crushml_report_sections_single");
    let model_path = dir.path().join("mixed.safetensors");

    let tensors = vec![
        // 1. Largest: 1024 bytes (F32, [16, 16])
        TensorData::from_f32("encoder.fc1.weight", vec![16, 16], &[0.25_f32; 256]),
        // 2. Tied second largest: 512 bytes (F32, [8, 16]) - "a_tied" sorts before "b_tied"
        TensorData::from_f32("a_tied.weight", vec![8, 16], &[0.125_f32; 128]),
        // 3. Tied second largest: 512 bytes (F16, [16, 16])
        TensorData {
            name: "b_tied.weight".into(),
            dtype: DType::F16,
            shape: vec![16, 16],
            raw: [0x00, 0x3C].repeat(256), // 1.0 in f16
        },
        // 4. Fourth largest: 256 bytes (F16, [128])
        TensorData {
            name: "embed.proj".into(),
            dtype: DType::F16,
            shape: vec![128],
            raw: [0x00, 0x38].repeat(128), // 0.5 in f16
        },
        // 5. Fifth largest: 128 bytes (I64, [16])
        TensorData {
            name: "token.ids".into(),
            dtype: DType::I64,
            shape: vec![16],
            raw: (0_i64..16).flat_map(|v| v.to_le_bytes()).collect(),
        },
        // 6. Sixth (excluded from top-5): 32 bytes (F32, [8])
        TensorData::from_f32("small.bias", vec![8], &[0.01_f32; 8]),
        // 7. Seventh (excluded from top-5): 16 bytes (U8, [16])
        TensorData {
            name: "tiny.mask".into(),
            dtype: DType::U8,
            shape: vec![16],
            raw: vec![1_u8; 16],
        },
    ];
    write_safetensors(&model_path, &tensors, None).unwrap();

    let result = sweep(&model_path, dir.path().join("out")).unwrap();
    let report = fs::read_to_string(&result.report_path).unwrap();

    // Verify DType Breakdown section (sorted by descending total bytes):
    // F32: 3 tensors, 1024 + 512 + 32 = 1568 bytes (1.53 KB)
    // F16: 2 tensors, 512 + 256 = 768 bytes (0.75 KB)
    // I64: 1 tensor, 128 bytes (0.12 KB)
    // U8:  1 tensor, 16 bytes (0.02 KB)
    let dtype_section_idx = report
        .find("## DType Breakdown")
        .expect("report.md should include DType Breakdown section");
    let top_section_idx = report
        .find("## Top 5 Largest Tensors")
        .expect("report.md should include Top 5 Largest Tensors section");
    assert!(dtype_section_idx < top_section_idx);

    let dtype_section = &report[dtype_section_idx..top_section_idx];
    let f32_row = "| `F32` | 3 | 1568 | 1.53 KB |";
    let f16_row = "| `F16` | 2 | 768 | 0.75 KB |";
    let i64_row = "| `I64` | 1 | 128 | 0.12 KB |";
    let u8_row = "| `U8` | 1 | 16 | 0.02 KB |";
    for row in [f32_row, f16_row, i64_row, u8_row] {
        assert!(
            dtype_section.contains(row),
            "expected dtype row '{row}' in:\n{dtype_section}"
        );
    }
    assert!(dtype_section.find(f32_row) < dtype_section.find(f16_row));
    assert!(dtype_section.find(f16_row) < dtype_section.find(i64_row));
    assert!(dtype_section.find(i64_row) < dtype_section.find(u8_row));

    // Verify Top 5 Largest Tensors section:
    let top_section = &report[top_section_idx..];
    let expected_top = [
        "| 1 | `encoder.fc1.weight` | `F32` | `[16, 16]` | 1024 | 1.00 KB |",
        "| 2 | `a_tied.weight` | `F32` | `[8, 16]` | 512 | 0.50 KB |",
        "| 3 | `b_tied.weight` | `F16` | `[16, 16]` | 512 | 0.50 KB |",
        "| 4 | `embed.proj` | `F16` | `[128]` | 256 | 0.25 KB |",
        "| 5 | `token.ids` | `I64` | `[16]` | 128 | 0.12 KB |",
    ];
    let mut prev_pos = 0;
    for row in expected_top {
        let pos = top_section
            .find(row)
            .unwrap_or_else(|| panic!("expected top-5 row '{row}' in:\n{top_section}"));
        assert!(pos > prev_pos, "rows should appear in rank order");
        prev_pos = pos;
    }
    assert!(
        !top_section.contains("small.bias"),
        "6th largest tensor should not appear in top-5 table"
    );
    assert!(
        !top_section.contains("tiny.mask"),
        "7th largest tensor should not appear in top-5 table"
    );
}

#[test]
fn test_report_md_dtype_breakdown_and_top_5_sharded() {
    let dir = TempDir::new("crushml_report_sections_sharded");

    let shard1 = vec![
        TensorData::from_f32("layer0.weight", vec![16, 16], &[0.2_f32; 256]), // 1024 B
        TensorData {
            name: "layer0.scale_f16".into(),
            dtype: DType::F16,
            shape: vec![64],
            raw: [0x00, 0x3C].repeat(64), // 128 B
        },
        TensorData {
            name: "meta.flags".into(),
            dtype: DType::U8,
            shape: vec![8],
            raw: vec![1_u8; 8], // 8 B (6th largest, excluded from top-5)
        },
    ];
    let shard2 = vec![
        TensorData::from_f32("layer1.weight", vec![8, 16], &[-0.1_f32; 128]), // 512 B
        TensorData {
            name: "layer1.proj_f16".into(),
            dtype: DType::F16,
            shape: vec![128],
            raw: [0x00, 0x38].repeat(128), // 256 B
        },
        TensorData {
            name: "vocab.ids".into(),
            dtype: DType::I64,
            shape: vec![8],
            raw: (0_i64..8).flat_map(|v| v.to_le_bytes()).collect(), // 64 B
        },
    ];

    let shards = vec![(SHARD_1, shard1.clone()), (SHARD_2, shard2.clone())];
    let checkpoint = write_sharded(dir.path(), &shards);

    let single_path = dir.path().join("merged.safetensors");
    let mut merged = Vec::new();
    merged.extend(shard1);
    merged.extend(shard2);
    write_safetensors(&single_path, &merged, None).unwrap();

    let sharded_res = sweep(&checkpoint, dir.path().join("out_sharded")).unwrap();
    let single_res = sweep(&single_path, dir.path().join("out_single")).unwrap();

    let sharded_report = fs::read_to_string(&sharded_res.report_path).unwrap();
    let single_report = fs::read_to_string(&single_res.report_path).unwrap();

    let sharded_tail = &sharded_report[sharded_report
        .find("## DType Breakdown")
        .expect("sharded report.md should include DType Breakdown")..];
    let single_tail = &single_report[single_report
        .find("## DType Breakdown")
        .expect("single report.md should include DType Breakdown")..];

    assert_eq!(
        sharded_tail, single_tail,
        "sharded and single-file report.md summary sections should match identically"
    );

    assert!(sharded_tail.contains("| `F32` | 2 | 1536 | 1.50 KB |"));
    assert!(sharded_tail.contains("| `F16` | 2 | 384 | 0.38 KB |"));
    assert!(sharded_tail.contains("| `I64` | 1 | 64 | 0.06 KB |"));
    assert!(sharded_tail.contains("| `U8` | 1 | 8 | 0.01 KB |"));
    assert!(sharded_tail.contains("| 1 | `layer0.weight` | `F32` | `[16, 16]` | 1024 | 1.00 KB |"));
    assert!(sharded_tail.contains("| 2 | `layer1.weight` | `F32` | `[8, 16]` | 512 | 0.50 KB |"));
    assert!(sharded_tail.contains("| 3 | `layer1.proj_f16` | `F16` | `[128]` | 256 | 0.25 KB |"));
    assert!(sharded_tail.contains("| 4 | `layer0.scale_f16` | `F16` | `[64]` | 128 | 0.12 KB |"));
    assert!(sharded_tail.contains("| 5 | `vocab.ids` | `I64` | `[8]` | 64 | 0.06 KB |"));
    assert!(!sharded_tail.contains("meta.flags"));
}

#[test]
fn test_results_json_legacy_deserialization_backward_compatible() {
    let legacy_json = r#"{
      "run_id": "run-legacy",
      "source_model": "legacy.safetensors",
      "backend": "rust-safetensors",
      "tensor_count": 2,
      "total_params": 16,
      "recommended_variant": "fp16",
      "baseline_size_kb": 1.0,
      "best_size_kb": 0.5,
      "compression_ratio": 2.0,
      "variants": [
        {
          "variant": "fp16",
          "dtype": "F16",
          "size_kb": 0.5,
          "size_reduction_pct": 50.0,
          "accuracy": null,
          "accuracy_delta": null,
          "cosine_sim": 0.999999,
          "max_abs_diff": 0.0001,
          "flipped_samples": 0,
          "p50_ms": 0.1,
          "p95_ms": 0.2,
          "artifact": "model_fp16.safetensors"
        }
      ],
      "flips": [],
      "output_dir": ".crushml/run-legacy",
      "best_artifact_path": "model_fp16.safetensors",
      "rust_snippet_path": "infer.rs",
      "ts_snippet_path": "infer.ts",
      "report_path": "report.md",
      "results_path": "results.json"
    }"#;

    let parsed: CrushResult =
        serde_json::from_str(legacy_json).expect("legacy results.json must remain deserializable");
    assert_eq!(parsed.run_id, "run-legacy");
    assert_eq!(parsed.variants.len(), 1);
    assert_eq!(parsed.variants[0].sqnr_db, None);
    assert_eq!(parsed.variants[0].rmse, None);
    assert!(parsed.keep_fp16_patterns.is_empty());
    assert!(parsed.fp16_kept_tensors.is_empty());
}

#[test]
fn test_keep_fp16_preserves_matching_layers_in_int8_and_int4() {
    let dir = TempDir::new("crushml_keep_fp16_mixed");
    let model_path = dir.path().join("model.safetensors");
    let tensors = vec![
        TensorData::from_f32(
            "layer0.weight",
            vec![16, 16],
            &(0..256)
                .map(|i| ((i as f32) - 128.0) * 0.01)
                .collect::<Vec<_>>(),
        ),
        TensorData::from_f32(
            "layer0.norm.weight",
            vec![16],
            &(0..16).map(|i| 0.5 + (i as f32) * 0.05).collect::<Vec<_>>(),
        ),
        TensorData::from_f32(
            "head.weight",
            vec![8, 16],
            &(0..128)
                .map(|i| ((i as f32) - 64.0) * 0.02)
                .collect::<Vec<_>>(),
        ),
        TensorData::from_f32(
            "head.bias",
            vec![8],
            &(0..8).map(|i| (i as f32) * 0.01).collect::<Vec<_>>(),
        ),
        TensorData {
            name: "vocab.ids".into(),
            dtype: DType::I64,
            shape: vec![4],
            raw: (0_i64..4).flat_map(|v| v.to_le_bytes()).collect(),
        },
    ];
    write_safetensors(&model_path, &tensors, None).unwrap();

    let result = run_crush(&CrushConfig {
        model_path: Some(model_path),
        output_dir: dir.path().join("out"),
        keep_fp16: vec!["Norm".into(), "head".into()],
        ..Default::default()
    })
    .unwrap();

    assert_eq!(result.keep_fp16_patterns, vec!["norm", "head"]);
    assert_eq!(
        result.fp16_kept_tensors,
        vec!["head.bias", "head.weight", "layer0.norm.weight"]
    );

    let fp16_file =
        read_safetensors_with_metadata(Path::new(&result.variants[1].artifact)).unwrap();
    let kept_names = ["layer0.norm.weight", "head.weight", "head.bias"];

    for variant_idx in [2, 3, 4] {
        let file =
            read_safetensors_with_metadata(Path::new(&result.variants[variant_idx].artifact))
                .unwrap();
        assert_eq!(
            file.metadata
                .get(KEEP_FP16_METADATA_KEY)
                .map(String::as_str),
            Some("norm,head")
        );

        for name in kept_names {
            let t = file
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("missing kept tensor '{name}' in variant {variant_idx}"));
            let ref_t = fp16_file.tensors.iter().find(|t| t.name == name).unwrap();
            assert_eq!(t.dtype, DType::F16);
            assert_eq!(t.shape, ref_t.shape);
            assert_eq!(t.raw, ref_t.raw);
            assert!(
                !file
                    .tensors
                    .iter()
                    .any(|s| s.name == format!("{name}.scale")),
                "kept tensor '{name}' must not emit a .scale tensor"
            );
        }

        let compressed = file
            .tensors
            .iter()
            .find(|t| t.name == "layer0.weight")
            .unwrap();
        let expected_dtype = if variant_idx == 4 {
            DType::U8
        } else {
            DType::I8
        };
        assert_eq!(compressed.dtype, expected_dtype);
        assert!(file.tensors.iter().any(|s| s.name == "layer0.weight.scale"));

        let passthrough = file.tensors.iter().find(|t| t.name == "vocab.ids").unwrap();
        assert_eq!(passthrough.dtype, DType::I64);
    }

    let int4_file =
        read_safetensors_with_metadata(Path::new(&result.variants[4].artifact)).unwrap();
    let shapes_json = int4_file.metadata.get(INT4_SHAPES_METADATA_KEY).unwrap();
    let shapes: std::collections::BTreeMap<String, Vec<usize>> =
        serde_json::from_str(shapes_json).unwrap();
    assert_eq!(shapes.get("layer0.weight"), Some(&vec![16, 16]));
    for name in kept_names {
        assert!(!shapes.contains_key(name));
    }

    let dequant_out = dir.path().join("dequant.safetensors");
    let summary = dequantize_safetensors(
        Path::new(&result.variants[4].artifact),
        &dequant_out,
        INT4_BLOCK_SIZE,
    )
    .unwrap();
    assert_eq!(summary.dequantized_fp16, 3);
    assert_eq!(summary.dequantized_int4, 1);
    assert_eq!(summary.passthrough, 1);

    let report = fs::read_to_string(&result.report_path).unwrap();
    assert!(
        report.contains("- **Keep FP16:** `norm, head` (3 tensors kept in `F16` for INT8/INT4)")
    );

    let saved: CrushResult =
        serde_json::from_str(&fs::read_to_string(&result.results_path).unwrap()).unwrap();
    assert_eq!(saved.keep_fp16_patterns, vec!["norm", "head"]);
    assert_eq!(saved.fp16_kept_tensors, result.fp16_kept_tensors);
}

#[test]
fn test_keep_fp16_empty_matches_default_behavior() {
    let dir = TempDir::new("crushml_keep_fp16_empty");
    let result = run_crush(&CrushConfig {
        demo: true,
        output_dir: dir.path().join("out"),
        keep_fp16: Vec::new(),
        ..Default::default()
    })
    .unwrap();

    assert!(result.keep_fp16_patterns.is_empty());
    assert!(result.fp16_kept_tensors.is_empty());

    let report = fs::read_to_string(&result.report_path).unwrap();
    assert!(!report.contains("**Keep FP16:**"));

    let int4_file =
        read_safetensors_with_metadata(Path::new(&result.variants[4].artifact)).unwrap();
    assert!(!int4_file.metadata.contains_key(KEEP_FP16_METADATA_KEY));
}

#[test]
fn test_keep_fp16_all_float_tensors_matches_fp16_metrics() {
    let dir = TempDir::new("crushml_keep_fp16_all");
    let result = run_crush(&CrushConfig {
        demo: true,
        output_dir: dir.path().join("out"),
        keep_fp16: vec!["layer".into(), "head".into()],
        ..Default::default()
    })
    .unwrap();

    assert_eq!(result.fp16_kept_tensors.len(), 6);
    let fp16 = &result.variants[1];
    for variant in &result.variants[2..5] {
        assert_eq!(variant.cosine_sim, fp16.cosine_sim);
        assert_eq!(variant.sqnr_db, fp16.sqnr_db);
        assert_eq!(variant.rmse, fp16.rmse);
        assert_eq!(variant.max_abs_diff, fp16.max_abs_diff);
        assert_eq!(variant.flipped_samples, fp16.flipped_samples);

        let file = read_safetensors_with_metadata(Path::new(&variant.artifact)).unwrap();
        assert!(!file.tensors.iter().any(|t| t.name.ends_with(".scale")));
        assert!(file.tensors.iter().all(|t| t.dtype == DType::F16));
    }
}

#[test]
fn test_cli_keep_fp16_flag_and_validation() {
    let dir = TempDir::new("crushml_cli_keep_fp16");

    let ok = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "--keep-fp16", "Head", "--json", "--output"])
        .arg(dir.path().join("ok"))
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let parsed: CrushResult = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(parsed.keep_fp16_patterns, vec!["head"]);
    assert_eq!(parsed.fp16_kept_tensors, vec!["head.weight", "head.bias"]);

    let bad_empty = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["run", "--demo", "--keep-fp16", "head,", "--output"])
        .arg(dir.path().join("bad_empty"))
        .output()
        .unwrap();
    assert_eq!(bad_empty.status.code(), Some(2));

    let bad_gguf = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args([
            "run",
            "--demo",
            "--format",
            "gguf",
            "--keep-fp16",
            "head",
            "--output",
        ])
        .arg(dir.path().join("bad_gguf"))
        .output()
        .unwrap();
    assert_eq!(bad_gguf.status.code(), Some(2));
}

#[test]
fn test_cli_inspect_sort_and_top() {
    let dir = TempDir::new("crushml_cli_inspect_sort_top");
    let model = dir.path().join("model.safetensors");
    let tensors = [
        // 16 params, 64 bytes (largest byte size, fewer params than z_i8)
        TensorData::from_f32("b_f32", vec![4, 4], &[0.5; 16]),
        // 24 params, 24 bytes (most params, smallest non-zero byte size)
        TensorData {
            name: "z_i8".into(),
            dtype: DType::I8,
            shape: vec![24],
            raw: vec![0u8; 24],
        },
        // 16 params, 32 bytes (ties params with b_f32, broken by bytes desc)
        TensorData {
            name: "a_f16".into(),
            dtype: DType::F16,
            shape: vec![16],
            raw: vec![0u8; 32],
        },
    ];
    write_safetensors(&model, &tensors, None).unwrap();

    let bin = env!("CARGO_BIN_EXE_crushml");
    let run_names = |extra: &[&str]| -> (serde_json::Value, Vec<String>) {
        let out = Command::new(bin)
            .args(["inspect"])
            .arg(&model)
            .arg("--json")
            .args(extra)
            .output()
            .expect("run crushml inspect");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let summary: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let names = summary["top_tensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_string())
            .collect();
        (summary, names)
    };

    // Full checkpoint aggregates are preserved across every sort/top combination.
    let check_totals = |summary: &serde_json::Value| {
        assert_eq!(summary["tensor_count"], 3);
        assert_eq!(summary["total_params"], 16 + 24 + 16);
        assert_eq!(summary["total_bytes"], 64 + 24 + 32);
        assert_eq!(summary["dtype_totals"].as_array().unwrap().len(), 3);
    };

    let (summary, names) = run_names(&["--sort", "size"]);
    check_totals(&summary);
    assert_eq!(names, vec!["b_f32", "a_f16", "z_i8"]);

    let (summary, names) = run_names(&["--sort", "params"]);
    check_totals(&summary);
    assert_eq!(names, vec!["z_i8", "b_f32", "a_f16"]);

    let (summary, names) = run_names(&["--sort", "name"]);
    check_totals(&summary);
    assert_eq!(names, vec!["a_f16", "b_f32", "z_i8"]);

    let (summary, names) = run_names(&["--sort", "params", "--top", "2"]);
    check_totals(&summary);
    assert_eq!(names, vec!["z_i8", "b_f32"]);

    let (summary, names) = run_names(&["--top", "0"]);
    check_totals(&summary);
    assert!(names.is_empty());

    let (summary, names) = run_names(&["--sort", "name", "--top", "100"]);
    check_totals(&summary);
    assert_eq!(names, vec!["a_f16", "b_f32", "z_i8"]);

    // Text output reflects sort heading and truncation.
    let text_params = Command::new(bin)
        .args(["inspect"])
        .arg(&model)
        .args(["--sort", "params", "--top", "1"])
        .output()
        .expect("run crushml inspect text --sort params --top 1");
    assert!(text_params.status.success());
    let stdout = String::from_utf8(text_params.stdout).unwrap();
    assert!(
        stdout.contains("Tensors sorted by params (1 of 3):"),
        "{stdout}"
    );
    assert!(stdout.contains("z_i8"), "{stdout}");
    assert!(!stdout.contains("b_f32"), "{stdout}");
    assert!(!stdout.contains("a_f16"), "{stdout}");

    let text_name = Command::new(bin)
        .args(["inspect"])
        .arg(&model)
        .args(["--sort", "name", "--top", "1"])
        .output()
        .expect("run crushml inspect text --sort name --top 1");
    assert!(text_name.status.success());
    let stdout = String::from_utf8(text_name.stdout).unwrap();
    assert!(
        stdout.contains("Tensors sorted by name (1 of 3):"),
        "{stdout}"
    );
    assert!(stdout.contains("a_f16"), "{stdout}");
    assert!(!stdout.contains("b_f32"), "{stdout}");
    assert!(!stdout.contains("z_i8"), "{stdout}");

    // Invalid flag values rejected by clap with exit code 2.
    for args in [
        &["--sort", "bogus"][..],
        &["--top", "notanumber"][..],
        &["--top", "-1"][..],
    ] {
        let bad = Command::new(bin)
            .args(["inspect"])
            .arg(&model)
            .args(args)
            .output()
            .expect("run crushml inspect with invalid flags");
        assert_eq!(bad.status.code(), Some(2), "args={args:?}");
        assert!(bad.stdout.is_empty(), "args={args:?}");
    }
}

#[test]
fn test_mixed_precision_budget_beats_uniform_on_heterogeneous_tensors() {
    let n = 1024usize;
    let outlier_weights: Vec<f32> = (0..n)
        .map(|i| {
            if i % 32 == 0 {
                12.0
            } else if i % 32 == 1 {
                -9.5
            } else {
                ((i as f32) * 0.17).sin() * 0.05
            }
        })
        .collect();
    let uniform_mlp: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).cos() * 0.08).collect();
    let smooth_up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).cos() * 0.08).collect();
    let smooth_proj: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin() * 0.08).collect();

    let sse = |orig: &[f32], recon: &[f32]| -> f64 {
        orig.iter()
            .zip(recon.iter())
            .map(|(&a, &b)| {
                let d = (a as f64) - (b as f64);
                d * d
            })
            .sum()
    };

    let build_profile = |name: &str, vals: &[f32]| -> TensorBudgetProfile {
        let q4 = quantize_int4_packed(vals, INT4_BLOCK_SIZE);
        let r4 = dequantize_int4_packed(&q4, INT4_BLOCK_SIZE);
        let b4 = (q4.packed.len() + q4.scales.len() * 4) as u64;

        let q8 = quantize_int8_symmetric(vals, &[n], false);
        let r8 = dequantize_int8(&q8, &[n]);
        let b8 = (q8.data.len() + q8.scales.len() * 4) as u64;

        let q16 = quantize_fp16_bytes(vals);
        let r16 = dequantize_fp16_bytes(&q16);
        let b16 = q16.len() as u64;

        TensorBudgetProfile {
            name: name.to_string(),
            bytes_by_precision: [b4, b8, b16],
            error_by_precision: [sse(vals, &r4), sse(vals, &r8), sse(vals, &r16)],
        }
    };

    let profiles = vec![
        build_profile("attn.outlier_proj", &outlier_weights),
        build_profile("mlp.gate", &uniform_mlp),
        build_profile("mlp.up", &smooth_up),
        build_profile("mlp.down", &smooth_proj),
    ];

    let uniform_int4_error: f64 = profiles.iter().map(|p| p.error_by_precision[0]).sum();
    let uniform_int8_bytes: u64 = profiles.iter().map(|p| p.bytes_by_precision[1]).sum();
    let uniform_int8_error: f64 = profiles.iter().map(|p| p.error_by_precision[1]).sum();

    let plan = allocate_mixed_precision_budget(&profiles, uniform_int8_bytes).unwrap();
    assert!(!plan.saturated);
    assert!(plan.total_bytes <= uniform_int8_bytes);
    assert!(
        plan.total_error < uniform_int4_error,
        "mixed plan error {} must beat uniform INT4 {}",
        plan.total_error,
        uniform_int4_error
    );
    assert!(
        plan.total_error < uniform_int8_error,
        "mixed plan error {} must beat uniform INT8 {} at the same {} byte budget",
        plan.total_error,
        uniform_int8_error,
        uniform_int8_bytes
    );

    let outlier_alloc = plan
        .allocations
        .iter()
        .find(|a| a.name == "attn.outlier_proj")
        .unwrap();
    assert_eq!(outlier_alloc.precision, AllocPrecision::Fp16);

    // JSON round-trip preserves the plan fields within floating-point tolerance.
    let json = serde_json::to_string(&plan).unwrap();
    let decoded: MixedPrecisionPlan = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.target_bytes, plan.target_bytes);
    assert_eq!(decoded.total_bytes, plan.total_bytes);
    assert_eq!(decoded.saturated, plan.saturated);
    assert!((decoded.total_error - plan.total_error).abs() < 1e-12);
    assert_eq!(decoded.allocations.len(), plan.allocations.len());
    for (a, b) in decoded.allocations.iter().zip(plan.allocations.iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.precision, b.precision);
        assert_eq!(a.bytes, b.bytes);
        assert!((a.error - b.error).abs() < 1e-12);
    }
}

#[test]
fn skip_1d_preserves_or_improves_int8_and_int4_cosine_similarity() {
    let normal_dir = TempDir::new("crushml_skip1d_normal");
    let skip_dir = TempDir::new("crushml_skip1d_enabled");

    let normal = run_crush(&CrushConfig {
        demo: true,
        skip_1d: false,
        output_dir: normal_dir.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap();

    let skipped = run_crush(&CrushConfig {
        demo: true,
        skip_1d: true,
        output_dir: skip_dir.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap();

    for variant in ["int8_tensor", "int8_channel", "int4_packed"] {
        let before = normal
            .variants
            .iter()
            .find(|v| v.variant == variant)
            .unwrap()
            .cosine_sim;
        let after = skipped
            .variants
            .iter()
            .find(|v| v.variant == variant)
            .unwrap()
            .cosine_sim;

        println!("{variant}: normal={before:.8}, skip_1d={after:.8}");
        assert!(
            after >= before,
            "{variant}: skip_1d reduced cosine similarity"
        );
    }
}

#[test]
fn test_mixed_precision_budget_direct_int4_to_fp16_upgrade() {
    let profiles = vec![
        TensorBudgetProfile {
            name: "non_monotonic".into(),
            bytes_by_precision: [100, 200, 400],
            // INT8 is worse than INT4, so the allocator must skip INT8 and jump to FP16.
            error_by_precision: [10.0, 12.0, 0.2],
        },
        TensorBudgetProfile {
            name: "stable".into(),
            bytes_by_precision: [100, 200, 400],
            error_by_precision: [1.0, 0.8, 0.6],
        },
    ];

    let plan = allocate_mixed_precision_budget(&profiles, 500).unwrap();
    assert_eq!(plan.total_bytes, 500);
    assert_eq!(plan.allocations[0].precision, AllocPrecision::Fp16);
    assert_eq!(plan.allocations[1].precision, AllocPrecision::Int4);
    assert!(!plan.saturated);
}

#[test]
fn skip_1d_preserves_original_dtype_and_bytes_in_int8_and_int4() {
    let output_dir = TempDir::new("crushml_skip1d_exact");

    let result = run_crush(&CrushConfig {
        demo: true,
        skip_1d: true,
        output_dir: output_dir.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap();

    let baseline = result
        .variants
        .iter()
        .find(|v| v.variant == "fp32_baseline")
        .expect("FP32 baseline must exist");

    let original = read_safetensors(Path::new(&baseline.artifact)).unwrap();

    let one_d: Vec<_> = original
        .iter()
        .filter(|tensor| tensor.shape.len() <= 1)
        .collect();

    assert!(
        !one_d.is_empty(),
        "Demo fixture must contain a 1D or scalar tensor"
    );

    for variant in ["int8_tensor", "int8_channel", "int4_packed"] {
        let report = result
            .variants
            .iter()
            .find(|v| v.variant == variant)
            .unwrap_or_else(|| panic!("Missing {variant}"));

        let output = read_safetensors(Path::new(&report.artifact)).unwrap();

        for original_tensor in &one_d {
            let preserved = output
                .iter()
                .find(|tensor| tensor.name == original_tensor.name)
                .unwrap_or_else(|| panic!("{variant}: missing tensor {}", original_tensor.name));

            assert_eq!(
                preserved.dtype, original_tensor.dtype,
                "{variant}: dtype changed for {}",
                original_tensor.name
            );

            assert_eq!(
                preserved.shape, original_tensor.shape,
                "{variant}: shape changed for {}",
                original_tensor.name
            );

            assert_eq!(
                preserved.raw, original_tensor.raw,
                "{variant}: bytes changed for {}",
                original_tensor.name
            );
        }

        println!(
            "PASS: {variant} preserved {} low-dimensional tensors",
            one_d.len()
        );
    }
}

#[test]
fn test_fp8_e4m3_and_e5m2_encode_roundtrip_via_safetensors() {
    let dir = TempDir::new("crushml_fp8_encode");
    let path = dir.path().join("fp8_encoded.safetensors");

    let e4m3_inputs = [
        0.0_f32,
        -0.0_f32,
        2f32.powi(-9),
        1.0_f32,
        -2.0_f32,
        448.0_f32,
        -448.0_f32,
        1000.0_f32,
        -1000.0_f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN.copysign(1.0),
        f32::NAN.copysign(-1.0),
    ];
    let e4m3_bytes = quantize_f8_e4m3(&e4m3_inputs);
    assert_eq!(
        e4m3_bytes,
        vec![0x00, 0x80, 0x01, 0x38, 0xC0, 0x7E, 0xFE, 0x7E, 0xFE, 0x7E, 0xFE, 0x7F, 0xFF]
    );

    let e5m2_inputs = [
        0.0_f32,
        -0.0_f32,
        2f32.powi(-16),
        1.0_f32,
        -2.0_f32,
        57344.0_f32,
        -57344.0_f32,
        100_000.0_f32,
        -100_000.0_f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN.copysign(1.0),
        f32::NAN.copysign(-1.0),
    ];
    let e5m2_bytes = quantize_f8_e5m2(&e5m2_inputs);
    assert_eq!(
        e5m2_bytes,
        vec![0x00, 0x80, 0x01, 0x3C, 0xC0, 0x7B, 0xFB, 0x7C, 0xFC, 0x7C, 0xFC, 0x7E, 0xFE]
    );

    let tensors = [
        TensorData {
            name: "e4m3".into(),
            dtype: DType::F8E4M3,
            shape: vec![e4m3_bytes.len()],
            raw: e4m3_bytes.clone(),
        },
        TensorData {
            name: "e5m2".into(),
            dtype: DType::F8E5M2,
            shape: vec![e5m2_bytes.len()],
            raw: e5m2_bytes.clone(),
        },
    ];
    write_safetensors(&path, &tensors, None).unwrap();
    let loaded = read_safetensors(&path).unwrap();

    let e4m3_decoded = loaded[0].to_f32().unwrap();
    assert_eq!(e4m3_decoded[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(e4m3_decoded[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(e4m3_decoded[2], 2f32.powi(-9));
    assert_eq!(e4m3_decoded[3], 1.0);
    assert_eq!(e4m3_decoded[4], -2.0);
    assert_eq!(e4m3_decoded[5], 448.0);
    assert_eq!(e4m3_decoded[6], -448.0);
    assert_eq!(e4m3_decoded[7], 448.0);
    assert_eq!(e4m3_decoded[8], -448.0);
    assert_eq!(e4m3_decoded[9], 448.0);
    assert_eq!(e4m3_decoded[10], -448.0);
    assert!(e4m3_decoded[11].is_nan() && e4m3_decoded[11].is_sign_positive());
    assert!(e4m3_decoded[12].is_nan() && e4m3_decoded[12].is_sign_negative());
    assert_eq!(
        dequantize_f8_e4m3(&e4m3_bytes)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        e4m3_decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let e5m2_decoded = loaded[1].to_f32().unwrap();
    assert_eq!(e5m2_decoded[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(e5m2_decoded[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(e5m2_decoded[2], 2f32.powi(-16));
    assert_eq!(e5m2_decoded[3], 1.0);
    assert_eq!(e5m2_decoded[4], -2.0);
    assert_eq!(e5m2_decoded[5], 57344.0);
    assert_eq!(e5m2_decoded[6], -57344.0);
    assert_eq!(e5m2_decoded[7], f32::INFINITY);
    assert_eq!(e5m2_decoded[8], f32::NEG_INFINITY);
    assert_eq!(e5m2_decoded[9], f32::INFINITY);
    assert_eq!(e5m2_decoded[10], f32::NEG_INFINITY);
    assert!(e5m2_decoded[11].is_nan() && e5m2_decoded[11].is_sign_positive());
    assert!(e5m2_decoded[12].is_nan() && e5m2_decoded[12].is_sign_negative());
    assert_eq!(
        dequantize_f8_e5m2(&e5m2_bytes)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        e5m2_decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Realistic weight vector round-trip preserves high cosine similarity.
    let weights: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.031).collect();
    let r_e4m3 = dequantize_f8_e4m3(&quantize_f8_e4m3(&weights));
    let r_e5m2 = dequantize_f8_e5m2(&quantize_f8_e5m2(&weights));
    assert!(cosine_similarity(&weights, &r_e4m3) > 0.998);
    assert!(cosine_similarity(&weights, &r_e5m2) > 0.994);
}

fn tensor_from_dtype_values(
    name: &str,
    dtype: DType,
    shape: Vec<usize>,
    values: &[f64],
) -> TensorData {
    let raw: Vec<u8> = match dtype {
        DType::BF16 => values
            .iter()
            .flat_map(|&v| half::bf16::from_f64(v).to_le_bytes())
            .collect(),
        DType::F16 => values
            .iter()
            .flat_map(|&v| half::f16::from_f64(v).to_le_bytes())
            .collect(),
        DType::F64 => values.iter().flat_map(|&v| v.to_le_bytes()).collect(),
        other => panic!("unsupported test dtype {other:?}"),
    };
    TensorData {
        name: name.into(),
        dtype,
        shape,
        raw,
    }
}

fn assert_all_dequantized_finite(path: &Path, tmp_dir: &Path, label: &str) -> Vec<TensorData> {
    let deq_path = tmp_dir.join(format!("deq_{label}.safetensors"));
    dequantize_safetensors(path, &deq_path, INT4_BLOCK_SIZE).expect("dequantize output");
    let tensors = read_safetensors(&deq_path).expect("read dequantized output");
    for t in &tensors {
        let vals = t.to_f32().expect("decode dequantized tensor");
        for (idx, &v) in vals.iter().enumerate() {
            assert!(
                v.is_finite(),
                "{label}: non-finite value {v} at tensor '{}' index {idx}",
                t.name
            );
        }
    }
    tensors
}

#[test]
fn test_decode_bf16_f16_f64_values_subnormals_and_edge_cases() {
    let f16_sub = half::f16::from_bits(1);
    let bf16_sub = half::bf16::from_bits(1);

    let t_bf16 = TensorData {
        name: "bf16".into(),
        dtype: DType::BF16,
        shape: vec![6],
        raw: [
            half::bf16::from_f32(0.0),
            half::bf16::from_f32(-0.0),
            half::bf16::from_f32(-1.5),
            bf16_sub,
            half::bf16::MAX,
            half::bf16::NAN,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect(),
    };
    let d_bf16 = t_bf16.to_f32().unwrap();
    assert_eq!(d_bf16[0], 0.0);
    assert!(d_bf16[1].is_sign_negative() && d_bf16[1] == 0.0);
    assert_eq!(d_bf16[2], -1.5);
    assert_eq!(d_bf16[3], bf16_sub.to_f32());
    assert!(d_bf16[3] > 0.0 && d_bf16[3].is_finite());
    assert!(d_bf16[4] > 1e38 && d_bf16[4].is_finite());
    assert!(d_bf16[5].is_nan());

    let t_f16 = TensorData {
        name: "f16".into(),
        dtype: DType::F16,
        shape: vec![6],
        raw: [
            half::f16::from_f32(0.0),
            half::f16::from_f32(-0.0),
            half::f16::from_f32(-2.25),
            f16_sub,
            half::f16::MAX,
            half::f16::INFINITY,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect(),
    };
    let d_f16 = t_f16.to_f32().unwrap();
    assert_eq!(d_f16[0], 0.0);
    assert!(d_f16[1].is_sign_negative() && d_f16[1] == 0.0);
    assert_eq!(d_f16[2], -2.25);
    assert_eq!(d_f16[3], f16_sub.to_f32());
    assert!(d_f16[3] > 0.0 && d_f16[3].is_finite());
    assert_eq!(d_f16[4], 65504.0);
    assert_eq!(d_f16[5], f32::INFINITY);

    let t_f64 = tensor_from_dtype_values(
        "f64",
        DType::F64,
        vec![6],
        &[0.0, -3.125, 1e-300, 1e100, -1e100, f64::NAN],
    );
    let d_f64 = t_f64.to_f32().unwrap();
    assert_eq!(d_f64[0], 0.0);
    assert_eq!(d_f64[1], -3.125);
    assert_eq!(d_f64[2], 0.0); // underflows below f32 subnormal range
    assert_eq!(d_f64[3], f32::INFINITY); // overflows above f32::MAX
    assert_eq!(d_f64[4], f32::NEG_INFINITY);
    assert!(d_f64[5].is_nan());
}

#[test]
fn test_run_and_quantize_handle_bf16_f16_f64_across_all_variants() {
    let dir = TempDir::new("crushml_input_prec");
    let values: Vec<f64> = (0..128)
        .map(|i| {
            let x = ((i as f64) - 64.0) * 0.03125;
            if i == 64 {
                0.0
            } else {
                x
            }
        })
        .collect();
    let quantized_variants = ["fp16", "int8_tensor", "int8_channel", "int4_packed"];

    for dtype in [DType::BF16, DType::F16, DType::F64] {
        let dtype_name = dtype.as_str().to_ascii_lowercase();
        let model = dir.path().join(format!("model_{dtype_name}.safetensors"));
        let tensor = tensor_from_dtype_values("layer.weight", dtype.clone(), vec![4, 32], &values);
        let reference = tensor.to_f32().unwrap();
        write_safetensors(&model, &[tensor], None).unwrap();

        // `crushml run` sweep across all variants
        let res = run_crush(&CrushConfig {
            model_path: Some(model.clone()),
            output_dir: dir.path().join(format!("out_{dtype_name}")),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(res.variants.len(), 5);
        for v in &res.variants {
            assert!(
                v.cosine_sim.is_finite(),
                "{dtype_name}/{} cosine_sim",
                v.variant
            );
            assert!(
                v.max_abs_diff.is_finite(),
                "{dtype_name}/{} max_abs_diff",
                v.variant
            );
            assert!(v.size_kb.is_finite(), "{dtype_name}/{} size_kb", v.variant);
            if let Some(sqnr) = v.sqnr_db {
                assert!(sqnr.is_finite(), "{dtype_name}/{} sqnr_db", v.variant);
            }
            if let Some(err) = v.rmse {
                assert!(err.is_finite(), "{dtype_name}/{} rmse", v.variant);
            }
            if v.variant == "fp16" {
                assert!(
                    v.cosine_sim > 0.9999,
                    "{dtype_name} fp16 cosine {}",
                    v.cosine_sim
                );
                if dtype == DType::F16 {
                    assert_eq!(v.max_abs_diff, 0.0, "F16 -> fp16 should be lossless");
                }
            } else if v.variant == "int8_tensor" || v.variant == "int8_channel" {
                assert!(
                    v.cosine_sim > 0.999,
                    "{dtype_name}/{} cosine {}",
                    v.variant,
                    v.cosine_sim
                );
            } else if v.variant == "int4_packed" {
                assert!(
                    v.cosine_sim > 0.98,
                    "{dtype_name} int4 cosine {}",
                    v.cosine_sim
                );
            }
            if v.variant != "fp32_baseline" {
                assert_all_dequantized_finite(
                    Path::new(&v.artifact),
                    dir.path(),
                    &format!("run_{dtype_name}_{}", v.variant),
                );
            }
        }

        // `crushml quantize` for each of the 4 quantized variants
        for prec in quantized_variants {
            let out_path = dir
                .path()
                .join(format!("quant_{dtype_name}_{prec}.safetensors"));
            let written = quantize_checkpoint(&model, prec, &out_path).unwrap();
            assert!(written > 0);
            let deq = assert_all_dequantized_finite(
                &out_path,
                dir.path(),
                &format!("quant_{dtype_name}_{prec}"),
            );
            let recon = deq[0].to_f32().unwrap();
            let sim = cosine_similarity(&reference, &recon);
            if prec == "fp16" {
                assert!(sim > 0.9999, "{dtype_name}/{prec} cosine {sim}");
                if dtype == DType::F16 {
                    assert_eq!(
                        recon, reference,
                        "F16 -> fp16 quantize should preserve values"
                    );
                }
            } else if prec == "int4_packed" {
                assert!(sim > 0.98, "{dtype_name}/{prec} cosine {sim}");
            } else {
                assert!(sim > 0.999, "{dtype_name}/{prec} cosine {sim}");
            }
        }
    }
}

#[test]
fn test_bf16_f16_f64_non_finite_and_overflow_inputs_do_not_leak_nan() {
    let dir = TempDir::new("crushml_nonfinite");
    let cases = [
        (
            DType::BF16,
            vec![
                0.0,
                -0.0,
                1.0,
                -2.0,
                1e20,  // valid BF16, overflows F16
                -1e20, // valid BF16, underflows F16
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1e-40, // BF16 subnormal
                0.5,
                -0.5,
                3.0,
                -3.0,
                0.25,
                -0.25,
            ],
        ),
        (
            DType::F16,
            vec![
                0.0,
                -0.0,
                1.0,
                -2.0,
                65504.0,
                -65504.0,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                half::f16::from_bits(1).to_f64(),
                0.5,
                -0.5,
                3.0,
                -3.0,
                0.25,
                -0.25,
            ],
        ),
        (
            DType::F64,
            vec![
                0.0,
                -0.0,
                1.0,
                -2.0,
                1e100,  // overflows f32
                -1e100, // overflows f32
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1e-300, // underflows f32
                0.5,
                -0.5,
                3.0,
                -3.0,
                0.25,
                -0.25,
            ],
        ),
    ];

    for (dtype, vals) in cases {
        let dtype_name = dtype.as_str().to_ascii_lowercase();
        let model = dir.path().join(format!("nf_{dtype_name}.safetensors"));
        let tensor = tensor_from_dtype_values("nf.weight", dtype.clone(), vec![2, 8], &vals);
        write_safetensors(&model, &[tensor], None).unwrap();

        let res = run_crush(&CrushConfig {
            model_path: Some(model.clone()),
            output_dir: dir.path().join(format!("nf_out_{dtype_name}")),
            ..Default::default()
        })
        .unwrap();

        // results.json must be valid JSON with no NaN leakage.
        let json_text = fs::read_to_string(&res.results_path).unwrap();
        let _parsed: serde_json::Value = serde_json::from_str(&json_text).unwrap();

        for v in &res.variants {
            assert!(
                v.cosine_sim.is_finite(),
                "{dtype_name}/{} cosine_sim",
                v.variant
            );
            assert!(
                v.max_abs_diff.is_finite(),
                "{dtype_name}/{} max_abs_diff",
                v.variant
            );
            assert!(v.size_kb.is_finite(), "{dtype_name}/{} size_kb", v.variant);
            if v.variant != "fp32_baseline" {
                let deq = assert_all_dequantized_finite(
                    Path::new(&v.artifact),
                    dir.path(),
                    &format!("nf_run_{dtype_name}_{}", v.variant),
                );
                if dtype == DType::BF16 && v.variant == "fp16" {
                    let out = deq[0].to_f32().unwrap();
                    assert_eq!(out[4], half::f16::MAX.to_f32());
                    assert_eq!(out[5], half::f16::MIN.to_f32());
                    assert_eq!(out[6], 0.0); // NaN sanitized to 0.0
                }
            }
        }

        for prec in ["fp16", "int8_tensor", "int8_channel", "int4_packed"] {
            let out_path = dir
                .path()
                .join(format!("nf_q_{dtype_name}_{prec}.safetensors"));
            quantize_checkpoint(&model, prec, &out_path).unwrap();
            assert_all_dequantized_finite(
                &out_path,
                dir.path(),
                &format!("nf_q_{dtype_name}_{prec}"),
            );
        }
    }
}

#[test]
fn test_subnormal_only_bf16_f16_f64_tensors_quantize_gracefully() {
    let dir = TempDir::new("crushml_subnormal");
    let f16_tiny = half::f16::from_bits(1).to_f64();
    let bf16_tiny = half::bf16::from_bits(1).to_f64();
    let cases = [
        (DType::BF16, vec![bf16_tiny; 16]),
        (DType::F16, vec![f16_tiny; 16]),
        (DType::F64, vec![1e-12; 16]),
    ];

    for (dtype, vals) in cases {
        let dtype_name = dtype.as_str().to_ascii_lowercase();
        let model = dir.path().join(format!("sub_{dtype_name}.safetensors"));
        let tensor = tensor_from_dtype_values("sub.weight", dtype.clone(), vec![2, 8], &vals);
        write_safetensors(&model, &[tensor], None).unwrap();

        let res = run_crush(&CrushConfig {
            model_path: Some(model.clone()),
            output_dir: dir.path().join(format!("sub_out_{dtype_name}")),
            ..Default::default()
        })
        .unwrap();
        for v in &res.variants {
            assert!(v.cosine_sim.is_finite());
            assert!(v.max_abs_diff.is_finite());
            if v.variant != "fp32_baseline" {
                let deq = assert_all_dequantized_finite(
                    Path::new(&v.artifact),
                    dir.path(),
                    &format!("sub_{dtype_name}_{}", v.variant),
                );
                let out = deq[0].to_f32().unwrap();
                if dtype == DType::F16 {
                    // Smallest F16 subnormal (~5.96e-8) exceeds the 1e-8 scale floor, so it is preserved.
                    if v.variant == "fp16" {
                        assert!(out.iter().all(|&x| x == f16_tiny as f32));
                    } else {
                        assert!(
                            out.iter().all(|&x| x.is_finite() && x > 0.0),
                            "{dtype_name}/{}",
                            v.variant
                        );
                    }
                } else if v.variant == "int8_tensor"
                    || v.variant == "int8_channel"
                    || v.variant == "int4_packed"
                {
                    // BF16 subnormal (~9.18e-41) and 1e-12 are <= 1e-8, hitting scale=1.0 -> 0.0.
                    assert!(out.iter().all(|&x| x == 0.0), "{dtype_name}/{}", v.variant);
                }
            }
        }
    }
}

#[test]
fn test_cli_quantize_accepts_bf16_and_f16_inputs() {
    let dir = TempDir::new("crushml_cli_prec");
    let bin = env!("CARGO_BIN_EXE_crushml");
    let model = dir.path().join("hf_bf16.safetensors");
    let vals: Vec<f64> = (0..64).map(|i| ((i as f64) - 32.0) * 0.0625).collect();
    write_safetensors(
        &model,
        &[tensor_from_dtype_values(
            "w",
            DType::BF16,
            vec![4, 16],
            &vals,
        )],
        None,
    )
    .unwrap();

    for prec in ["fp16", "int8_tensor", "int8_channel", "int4_packed"] {
        let out_path = dir.path().join(format!("cli_{prec}.safetensors"));
        let output = Command::new(bin)
            .args(["quantize"])
            .arg(&model)
            .args(["--precision", prec, "-o"])
            .arg(&out_path)
            .output()
            .expect("run crushml quantize on BF16 input");
        assert!(
            output.status.success(),
            "prec={prec} stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_all_dequantized_finite(&out_path, dir.path(), &format!("cli_bf16_{prec}"));
    }
}

#[test]
fn test_int4_salience_reduces_weighted_error_on_outlier_channels() {
    let rows = 8usize;
    let cols = 16usize;
    let shape = [rows, cols];
    let block_size = 16usize;

    // Channels 0..2 carry high activation salience with small weights;
    // channels 14..16 carry low salience with large outlier weights that
    // dominate unweighted block-wise min/max INT4 scaling.
    let mut importance = vec![1.0_f32; cols];
    importance[0] = 50.0;
    importance[1] = 40.0;
    importance[14] = 0.2;
    importance[15] = 0.2;

    let mut weights = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let sign = if r % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let rf = r as f32;
        weights[r * cols] = sign * (0.11 + rf * 0.015);
        weights[r * cols + 1] = -sign * (0.09 + rf * 0.012);
        for c in 2..14 {
            weights[r * cols + c] = (((r * 7 + c * 3) % 11) as f32 - 5.0) * 0.08;
        }
        weights[r * cols + 14] = sign * (5.2 + rf * 0.15);
        weights[r * cols + 15] = -sign * (4.8 + rf * 0.1);
    }

    let unweighted_q = quantize_int4_packed(&weights, block_size);
    let unweighted_recon = dequantize_int4_packed(&unweighted_q, block_size);

    let salience_q = quantize_int4_salience(&weights, &shape, block_size, &importance).unwrap();
    let salience_recon = dequantize_int4_salience(&salience_q);

    assert_eq!(salience_recon.len(), weights.len());
    assert!(salience_recon.iter().all(|v| v.is_finite()));
    assert!(salience_q.channel_scales[0] > salience_q.channel_scales[14]);

    let weighted_mse = |recon: &[f32]| -> f64 {
        weights
            .iter()
            .zip(recon.iter())
            .enumerate()
            .map(|(idx, (&w, &r))| {
                let imp = importance[idx % cols] as f64;
                let diff = w as f64 - r as f64;
                imp * imp * diff * diff
            })
            .sum()
    };

    let unweighted_err = weighted_mse(&unweighted_recon);
    let salience_err = weighted_mse(&salience_recon);
    assert!(
        salience_err < unweighted_err * 0.5,
        "expected salience INT4 weighted MSE ({salience_err}) to be well below unweighted ({unweighted_err})"
    );
}

#[test]
fn test_int4_salience_validation_and_non_finite_handling() {
    let weights = vec![0.5_f32; 16];

    // Degenerate shapes and mismatched lengths must return Err without panicking.
    assert!(quantize_int4_salience(&weights, &[], 8, &[1.0]).is_err());
    assert!(quantize_int4_salience(&[], &[0], 8, &[]).is_err());
    assert!(quantize_int4_salience(&[], &[0, 4], 8, &[1.0; 4]).is_err());
    assert!(quantize_int4_salience(&[], &[4, 0], 8, &[]).is_err());
    assert!(quantize_int4_salience(&weights, &[usize::MAX, 2], 8, &[1.0; 2]).is_err());
    assert!(quantize_int4_salience(&weights, &[2, 4], 8, &[1.0; 4]).is_err());
    assert!(quantize_int4_salience(&weights, &[2, 8], 8, &[1.0; 7]).is_err());
    assert!(quantize_int4_salience(&weights, &[2, 8], 8, &[1.0; 9]).is_err());

    // 1D and 3D valid shapes work cleanly.
    let q1d = quantize_int4_salience(&weights[..8], &[8], 8, &[1.0; 8]).unwrap();
    assert_eq!(dequantize_int4_salience(&q1d).len(), 8);
    let q3d = quantize_int4_salience(&weights, &[2, 2, 4], 8, &[1.0, 4.0, 1.0, 2.0]).unwrap();
    assert_eq!(dequantize_int4_salience(&q3d).len(), 16);

    // Zero, negative, NaN, and Inf importance values stay finite and safe.
    let all_invalid = [
        0.0,
        -0.0,
        -3.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -1.0,
    ];
    let q_invalid = quantize_int4_salience(&weights, &[2, 8], 8, &all_invalid).unwrap();
    let r_invalid = dequantize_int4_salience(&q_invalid);
    assert!(q_invalid.channel_scales.iter().all(|&s| s == 1.0));
    assert!(r_invalid.iter().all(|v| v.is_finite()));

    let mixed_imp = [
        100.0,
        0.0,
        -5.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0,
        2.0,
    ];
    let q_mixed = quantize_int4_salience(&weights, &[2, 8], 8, &mixed_imp).unwrap();
    let r_mixed = dequantize_int4_salience(&q_mixed);
    assert!(q_mixed
        .channel_scales
        .iter()
        .all(|s| s.is_finite() && *s > 0.0));
    assert!(r_mixed.iter().all(|v| v.is_finite()));

    // Non-finite weights and all-zero matrices never panic or emit NaN/Inf.
    let bad_weights = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        -0.5,
        0.25,
        0.0,
        f32::MIN,
    ];
    let q_bad = quantize_int4_salience(
        &bad_weights,
        &[1, 8],
        8,
        &[10.0, 1.0, 1.0, 50.0, 2.0, 0.1, 0.0, 5.0],
    )
    .unwrap();
    let r_bad = dequantize_int4_salience(&q_bad);
    assert!(r_bad.iter().all(|v| v.is_finite()));

    let zeros = vec![0.0_f32; 16];
    let q_zero = quantize_int4_salience(
        &zeros,
        &[2, 8],
        8,
        &[10.0, 0.5, 1.0, 2.0, 3.0, 0.1, 4.0, 8.0],
    )
    .unwrap();
    let r_zero = dequantize_int4_salience(&q_zero);
    assert!(r_zero.iter().all(|&v| v == 0.0));
}
