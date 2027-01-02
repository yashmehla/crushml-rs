//! CLI entrypoint for `crushml`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use clap_complete::{generate, Shell};
use crushml::codegen::{
    generate_onnx_python_snippet, generate_onnx_rust_snippet, generate_python_snippet,
    generate_rust_snippet, generate_ts_bundle_snippet,
};
use crushml::dequant::{dequantize_safetensors_with_options, DEFAULT_INT4_BLOCK_SIZE};
use crushml::diff::{diff_checkpoints, DiffSummary, TensorDiff};
use crushml::engine::{
    estimate_sweep_footprint, format_bytes_kb, format_params, is_onnx_path, parse_gguf_types,
    parse_keep_fp16, quantize_checkpoint, run_crush, run_crush_mmap, run_gguf_export,
    run_gguf_export_with_types, validate_int4_block_size, CrushConfig, SweepFootprint,
    INT4_BLOCK_SIZE,
};
use crushml::hf::resolve_model_path;
use crushml::quantize::{
    active_simd_backend, dequantize_fp16_bytes, dequantize_int4_packed, dequantize_int8,
    quantize_fp16_bytes, quantize_int4_packed, quantize_int8_symmetric,
};
use crushml::safetensors::{
    inspect_safetensors_strict_with_options, inspect_safetensors_with_options, CheckpointHealth,
    CheckpointSummary, InspectSort, DEFAULT_INSPECT_TOP_TENSORS,
};
use crushml::server::{serve_dashboard, serve_dashboard_with_output};

#[derive(Parser)]
#[command(
    name = "crushml",
    version,
    about = "Fast pure-Rust ML model quantizer, safetensors compressor, and edge bundler."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ExportFormat {
    Safetensors,
    Gguf,
}

#[derive(Clone, ValueEnum)]
enum CompletionShell {
    Bash,
    Zsh,
    Fish,
    Powershell,
}

#[derive(Clone, Copy, ValueEnum)]
enum Language {
    Rs,
    Ts,
    Py,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
enum InspectSortArg {
    #[default]
    Size,
    Params,
    Name,
}

impl From<InspectSortArg> for InspectSort {
    fn from(value: InspectSortArg) -> Self {
        match value {
            InspectSortArg::Size => InspectSort::Size,
            InspectSortArg::Params => InspectSort::Params,
            InspectSortArg::Name => InspectSort::Name,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Regenerate loaders from a saved results.json without quantizing again.
    Bundle {
        results_file: PathBuf,
        /// Variant to use (defaults to the report recommendation).
        #[arg(long)]
        variant: Option<String>,
        /// Generate only one language (defaults to all three).
        #[arg(long, value_enum)]
        lang: Option<Language>,
        /// Destination directory. Existing files are kept unless --overwrite is set.
        #[arg(short, long, default_value = ".", value_name = "DIR")]
        output: PathBuf,
        /// Replace existing snippet files for the selected languages.
        #[arg(long)]
        overwrite: bool,
    },
    /// Generate shell completion scripts.
    Completions {
        /// Shell to generate completions for.
        #[arg(value_enum)]
        shell: CompletionShell,
    },
    /// Print version, build platform, and Rayon thread count.
    Info {
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Diagnose the runtime platform, SIMD backend, threads, and loopback HTTP binding.
    Doctor {
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Quantize a .safetensors model (or --demo) across FP32, FP16, INT8, and INT4, or an .onnx model.
    Run {
        /// Path to a .safetensors file, a sharded checkpoint directory, its .index.json, or an .onnx model (omit when passing --demo).
        model_path: Option<PathBuf>,
        /// Output directory for compressed artifacts and reports.
        #[arg(short, long, default_value = ".crushml")]
        output: PathBuf,
        /// Output artifact format.
        #[arg(long, value_enum, default_value = "safetensors")]
        format: ExportFormat,
        /// Comma-separated GGUF quantization types to export (q4_0, q4_1, q5_0, q8_0, q8_1; requires --format gguf).
        #[arg(long, value_name = "TYPES")]
        gguf_types: Option<String>,
        /// Maximum allowed cosine similarity drop when auto-selecting the winner.
        #[arg(long, default_value_t = 0.015)]
        max_drop: f64,
        /// Exit with code 1 if the recommended variant's SQNR is below this many dB. N/A SQNR (such as an exact copy) passes. Not for GGUF or --ui.
        #[arg(long, value_name = "DB", allow_hyphen_values = true, value_parser = parse_min_sqnr, conflicts_with = "ui")]
        min_sqnr: Option<f64>,
        /// Search INT4 per-block clipping ratios (0.85, 0.90, 0.95, 1.0) to minimize MSE.
        #[arg(long)]
        int4_clip_search: bool,
        /// Preserve original precision for scalar and 1D tensors.
        #[arg(long)]
        skip_1d: bool,
        /// Block size for packed INT4 quantization (power of two >= 8).
        #[arg(long, default_value_t = INT4_BLOCK_SIZE)]
        block_size: usize,
        /// Comma-separated layer name patterns kept in FP16 for INT8/INT4 variants (e.g. norm,head,embeddings).
        #[arg(long, value_name = "PATTERNS")]
        keep_fp16: Option<String>,
        /// Run a built-in zero-setup quantization benchmark.
        #[arg(long)]
        demo: bool,
        /// Set Rayon worker threads for the SafeTensors sweep (at least 1).
        #[arg(short = 'j', long)]
        threads: Option<usize>,
        /// Use memory-mapped I/O (`memmap2`) when reading a .safetensors file or sharded checkpoint.
        #[arg(long)]
        mmap: bool,
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
        /// Suppress human-readable output without hiding errors or requested JSON.
        #[arg(short, long)]
        quiet: bool,
        /// Start --ui without opening a browser.
        #[arg(long)]
        no_browser: bool,
        /// Launch the local Pareto Frontier web studio after compression.
        #[arg(long)]
        ui: bool,
        /// Port for --ui server.
        #[arg(long, default_value_t = 8586)]
        port: u16,
    },
    /// Unpack a quantized .safetensors checkpoint (F16, INT8, packed INT4) back to F32.
    Dequant {
        /// Path to the quantized input .safetensors file.
        input: PathBuf,
        /// Output path for the reconstructed F32 .safetensors file.
        #[arg(short, long)]
        output: PathBuf,
        /// Block size used when unpacking packed INT4 tensors.
        #[arg(long, default_value_t = DEFAULT_INT4_BLOCK_SIZE)]
        block_size: usize,
        /// Omit crushml_* keys from output metadata, preserving other keys.
        #[arg(long)]
        strip_metadata: bool,
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Quantize a model to one precision and write a single .safetensors file.
    Quantize {
        /// Path to a .safetensors file, a sharded checkpoint directory, or its .index.json.
        input: PathBuf,
        /// Precision of the floating-point tensors in the output.
        #[arg(
            short,
            long,
            value_parser = ["fp16", "int8_tensor", "int8_channel", "int4_packed"]
        )]
        precision: String,
        /// Output .safetensors file. It must not exist yet.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Summarize tensor headers; optionally scan weight payloads for health problems.
    Inspect {
        /// Path to a .safetensors file, a sharded checkpoint directory, or its .index.json.
        model_path: PathBuf,
        /// Sort order for displayed tensors.
        #[arg(long, value_enum, default_value_t = InspectSortArg::Size)]
        sort: InspectSortArg,
        /// Maximum number of tensors to display.
        #[arg(long, default_value_t = DEFAULT_INSPECT_TOP_TENSORS, value_name = "N")]
        top: usize,
        /// Scan all floating-point tensors for NaN/Inf and fail on non-finite values or empty tensors.
        #[arg(long)]
        strict: bool,
        /// Estimate default sweep file sizes and the largest single tensor buffer from headers only.
        #[arg(long, conflicts_with = "strict")]
        estimate: bool,
        /// INT4 block size for --estimate (power of two >= 8; default: 32).
        #[arg(long, requires = "estimate")]
        block_size: Option<usize>,
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Compare two .safetensors checkpoints, two .gguf files, or two .onnx models tensor by tensor.
    Diff {
        /// Original .safetensors checkpoint or .onnx model.
        baseline: PathBuf,
        /// Checkpoint or model to compare against the baseline. It must have the same format.
        candidate: PathBuf,
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
        /// Hide exact matches with unchanged dtype and size. Checks still run on all tensors.
        #[arg(long)]
        only_changed: bool,
        /// Show counts and worst finite metrics across all tensors instead of individual rows.
        #[arg(long)]
        summary_only: bool,
        /// Fail if any comparable tensor has cosine below this limit (-1 to 1).
        #[arg(long, value_name = "F64", allow_negative_numbers = true, value_parser = parse_min_cosine)]
        min_cosine: Option<f64>,
        /// Fail if any comparable tensor has max absolute difference above this non-negative limit.
        #[arg(long, value_name = "F64", allow_negative_numbers = true, value_parser = parse_max_abs)]
        max_abs: Option<f64>,
        /// Also fail for missing or shape-mismatched tensors.
        #[arg(long)]
        strict: bool,
    },
    /// Benchmark FP16, INT8, and INT4 encode/decode throughput (MB/s and median latency).
    Bench {
        /// Synthetic FP32 input size in MiB (at least 1).
        #[arg(long, default_value_t = 16)]
        size_mb: usize,
        /// Number of timed iterations per variant (at least 1).
        #[arg(long, default_value_t = 5)]
        iters: usize,
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Open the local web studio for an existing results.json file.
    Ui {
        /// Path to results.json generated by `crushml run`.
        results_file: PathBuf,
        /// Port for local HTTP server.
        #[arg(long, default_value_t = 8586)]
        port: u16,
        /// Do not auto-open browser.
        #[arg(long)]
        no_browser: bool,
    },
    /// Evaluate quantized BERT retrieval recall@k against the FP32 baseline (requires --features eval).
    Eval {
        /// Path to a BERT model directory (config.json, tokenizer.json, model.safetensors).
        model_dir: PathBuf,
        /// Path to a UTF-8 text file with one corpus document per non-empty line.
        #[arg(long)]
        corpus: PathBuf,
        /// Path to a UTF-8 text file with one query per non-empty line.
        #[arg(long)]
        queries: PathBuf,
        /// Evaluate only one variant (fp32_baseline, fp16, int8_tensor, int8_channel, int4_packed).
        #[arg(long)]
        variant: Option<String>,
        /// Minimum acceptable recall@k in 0.0..=1.0; exits with code 1 if any evaluated variant falls below it.
        #[arg(long, allow_hyphen_values = true)]
        min_recall: Option<f64>,
        /// Token pooling strategy: mean (default) or cls.
        #[arg(long, default_value = "mean")]
        pooling: String,
        /// Maximum number of texts per embedding batch (default: all texts).
        #[arg(long, value_parser = parse_batch_size, allow_hyphen_values = true)]
        batch_size: Option<usize>,
        /// Use MSE-optimal clipping search when quantizing the int4_packed variant.
        #[arg(long)]
        int4_clip_search: bool,
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
        /// Print a Markdown summary for CI reports.
        #[arg(long, conflicts_with = "json")]
        markdown: bool,
    },
}

fn format_params_u64(params: u64) -> String {
    if let Ok(p) = usize::try_from(params) {
        format_params(p)
    } else {
        format!("{:.2}B", params as f64 / 1_000_000_000.0)
    }
}

fn format_shape(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
    format!("[{}]", dims.join(", "))
}

fn print_inspect_text(model_path: &Path, summary: &CheckpointSummary, sort: InspectSort) {
    println!("crushml inspect — {}", model_path.display());
    println!(
        "Tensors: {} | Params: {} ({}) | Size: {} ({} bytes)",
        summary.tensor_count,
        format_params_u64(summary.total_params),
        summary.total_params,
        format_bytes_kb(summary.total_bytes as f64 / 1024.0),
        summary.total_bytes
    );

    println!();
    println!("By dtype:");
    if summary.dtype_totals.is_empty() {
        println!("  (none)");
    } else {
        println!(
            "{:<12} {:>8} {:>12} {:>14}",
            "DType", "Tensors", "Params", "Size"
        );
        println!("{}", "-".repeat(49));
        for entry in &summary.dtype_totals {
            println!(
                "{:<12} {:>8} {:>12} {:>14}",
                entry.dtype,
                entry.tensor_count,
                format_params_u64(entry.params),
                format_bytes_kb(entry.bytes as f64 / 1024.0),
            );
        }
    }

    println!();
    let heading = match sort {
        InspectSort::Size => "Top largest tensors",
        InspectSort::Params => "Tensors sorted by params",
        InspectSort::Name => "Tensors sorted by name",
    };
    println!(
        "{heading} ({} of {}):",
        summary.top_tensors.len(),
        summary.tensor_count
    );
    if summary.top_tensors.is_empty() {
        println!("  (none)");
    } else {
        println!(
            "{:<32} {:<8} {:<18} {:>12} {:>14}",
            "Tensor", "DType", "Shape", "Params", "Size"
        );
        println!("{}", "-".repeat(88));
        for tensor in &summary.top_tensors {
            println!(
                "{:<32} {:<8} {:<18} {:>12} {:>14}",
                tensor.name,
                tensor.dtype,
                format_shape(&tensor.shape),
                format_params_u64(tensor.params),
                format_bytes_kb(tensor.bytes as f64 / 1024.0),
            );
        }
    }
}

fn print_inspect_estimate(estimate: &SweepFootprint) {
    println!();
    println!(
        "Default sweep footprint (header-only; INT4 block size {}):",
        estimate.int4_block_size
    );
    println!(
        "{:<16} {:>14} {:>14} {:>14} {:>16}",
        "Variant", "Payload (B)", "Scales (B)", "Header (B)", "File bytes"
    );
    for v in &estimate.variants {
        println!(
            "{:<16} {:>14} {:>14} {:>14} {:>16}",
            v.variant, v.payload_bytes, v.scale_bytes, v.header_bytes, v.estimated_size_bytes
        );
    }
    println!(
        "Total new variant files: {} bytes",
        estimate.estimated_total_output_bytes
    );
    println!(
        "Largest raw input tensor: {} bytes",
        estimate.largest_input_tensor_bytes
    );
    println!(
        "Largest single streaming tensor buffer: {} bytes (not peak process memory)",
        estimate.largest_streaming_buffer_bytes
    );
}

fn print_inspect_health(health: &CheckpointHealth) {
    println!();
    println!(
        "Strict health check: {}",
        if health.passed { "PASS" } else { "FAIL" }
    );
    println!(
        "NaN: {} | Inf: {} | Empty tensors: {} | Offending tensors: {}",
        health.nan_count,
        health.inf_count,
        health.empty_tensor_count,
        health.offending_tensors.len()
    );
    for tensor in &health.offending_tensors {
        println!(
            "  {:?} ({}): NaN={}, Inf={}, empty={}",
            tensor.name, tensor.dtype, tensor.nan_count, tensor.inf_count, tensor.empty
        );
    }
}

fn parse_batch_size(value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .ok()
        .filter(|size| *size > 0)
        .ok_or_else(|| "batch size must be a positive integer".to_owned())
}

fn parse_min_cosine(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|value| (-1.0..=1.0).contains(value))
        .ok_or_else(|| "must be a finite number in [-1, 1]".to_owned())
}

fn parse_max_abs(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or_else(|| "must be a finite, non-negative number".to_owned())
}

fn parse_min_sqnr(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| "must be a finite number of dB".to_owned())
}

/// Gate for `run --min-sqnr`. Only a finite SQNR below the limit fails, so an
/// equal value passes and so does N/A (for example an exact copy).
fn check_min_sqnr(variant: &str, sqnr_db: Option<f64>, limit: f64) -> Result<(), String> {
    match sqnr_db {
        Some(value) if value.is_finite() && value < limit => Err(format!(
            "SQNR of recommended variant {variant} is {value} dB, below --min-sqnr {limit} dB"
        )),
        _ => Ok(()),
    }
}

fn diff_check_violations(
    rows: &[TensorDiff],
    min_cosine: Option<f64>,
    max_abs: Option<f64>,
    strict: bool,
) -> Vec<String> {
    let mut violations = Vec::new();
    for row in rows {
        // Missing tensors and shape mismatches are reported by the diff but
        // only fail the gate when strict mode is enabled.
        if row.status != "matched" || row.reason == Some("shape mismatch") {
            if strict {
                violations.push(format!(
                    "tensor {:?}: --strict rejected {}",
                    row.name,
                    row.reason.unwrap_or(row.status)
                ));
            }
            continue;
        }

        if let Some(limit) = min_cosine {
            match row.cosine_similarity {
                Some(value) if value.is_finite() && value >= limit => {}
                Some(value) if value.is_finite() => violations.push(format!(
                    "tensor {:?}: cosine similarity {value} is below --min-cosine {limit}",
                    row.name
                )),
                _ => violations.push(format!(
                    "tensor {:?}: cannot evaluate --min-cosine {limit} ({})",
                    row.name,
                    row.reason.unwrap_or("cosine similarity unavailable")
                )),
            }
        }
        if let Some(limit) = max_abs {
            match row.max_abs_diff {
                Some(value) if value.is_finite() && value <= limit => {}
                Some(value) if value.is_finite() => violations.push(format!(
                    "tensor {:?}: max absolute difference {value} exceeds --max-abs {limit}",
                    row.name
                )),
                _ => violations.push(format!(
                    "tensor {:?}: cannot evaluate --max-abs {limit} ({})",
                    row.name,
                    row.reason.unwrap_or("max absolute difference unavailable")
                )),
            }
        }
    }
    violations
}

fn validate_max_drop(max_drop: f64) -> Result<(), String> {
    if (0.0..=1.0).contains(&max_drop) {
        Ok(())
    } else {
        Err("--max-drop must be between 0.0 and 1.0".to_string())
    }
}

#[cfg(any(feature = "eval", test))]
fn validate_min_recall(min_recall: f64) -> Result<(), String> {
    if min_recall.is_finite() && (0.0..=1.0).contains(&min_recall) {
        Ok(())
    } else {
        Err(format!(
            "--min-recall must be finite and between 0.0 and 1.0, got {min_recall}"
        ))
    }
}

#[cfg(feature = "eval")]
fn format_ranked_docs(docs: &[crushml::eval::RankedDoc]) -> String {
    docs.iter()
        .map(|d| format!("#{}({:.4})", d.corpus_index, d.score))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(feature = "eval")]
fn print_eval_text(report: &crushml::eval::RetrievalEvalReport) {
    println!(
        "crushml eval — model: {} | corpus: {} | queries: {} | metric: {} | pooling: {} | evaluation_mode: {}",
        report.model_dir,
        report.corpus_size,
        report.query_count,
        report.metric_label,
        report.pooling,
        report.evaluation_mode
    );
    println!(
        "FP32 baseline ({}): self-{} = {:.4}",
        report.baseline_variant, report.metric_label, report.baseline_self_recall
    );
    println!(
        "{:<14} {:>12} {:>12} {:>12} {:>24}",
        "Variant",
        report.metric_label,
        format!("mrr@{}", report.k),
        format!("ndcg@{}", report.k),
        "Mean Rank Displacement"
    );
    println!("{}", "-".repeat(80));
    for v in &report.variants {
        println!(
            "{:<14} {:>12.4} {:>12.4} {:>12.4} {:>24.4}",
            v.variant, v.recall_at_k, v.mrr_at_k, v.ndcg_at_k, v.mean_rank_displacement
        );
    }
    for v in &report.variants {
        println!();
        println!(
            "Worst {} changed queries for {} (lowest {}, tie-broken by largest mean rank displacement):",
            v.worst_queries.len(),
            v.variant,
            report.metric_label
        );
        for q in &v.worst_queries {
            println!(
                "  [q{}] {}={:.4} mrr@{}={:.4} ndcg@{}={:.4} mean_rank_disp={:.4} | {:?}",
                q.query_index,
                report.metric_label,
                q.recall_at_k,
                report.k,
                q.mrr_at_k,
                report.k,
                q.ndcg_at_k,
                q.mean_rank_displacement,
                q.query
            );
            println!(
                "    fp32    top-{}: {}",
                report.k,
                format_ranked_docs(&q.fp32_top_k)
            );
            println!(
                "    variant top-{}: {}",
                report.k,
                format_ranked_docs(&q.variant_top_k)
            );
        }
    }
}

fn validate_bench_args(size_mb: usize, iters: usize) -> Result<(), String> {
    if size_mb == 0 {
        return Err("--size-mb must be at least 1".to_string());
    }
    if iters == 0 {
        return Err("--iters must be at least 1".to_string());
    }
    Ok(())
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        (samples[mid - 1] + samples[mid]) / 2.0
    }
}

fn throughput_mb_s(size_mb: usize, ms: f64) -> f64 {
    if ms <= 0.0 {
        return 0.0;
    }
    (size_mb as f64) / (ms / 1000.0)
}

fn run_bench_variant<T, E, D>(
    variant: &str,
    size_mb: usize,
    iters: usize,
    encode: E,
    decode: D,
) -> serde_json::Value
where
    E: Fn() -> T,
    D: Fn(&T),
{
    let mut enc_samples = Vec::with_capacity(iters);
    let mut dec_samples = Vec::with_capacity(iters);

    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        let encoded = std::hint::black_box(encode());
        enc_samples.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = std::time::Instant::now();
        decode(&encoded);
        dec_samples.push(t1.elapsed().as_secs_f64() * 1000.0);
    }

    let encode_p50_ms = median_ms(&mut enc_samples);
    let decode_p50_ms = median_ms(&mut dec_samples);

    serde_json::json!({
        "variant": variant,
        "encode_p50_ms": encode_p50_ms,
        "encode_mb_s": throughput_mb_s(size_mb, encode_p50_ms),
        "decode_p50_ms": decode_p50_ms,
        "decode_mb_s": throughput_mb_s(size_mb, decode_p50_ms),
    })
}

fn bundle(
    results_file: &Path,
    variant: Option<&str>,
    lang: Option<Language>,
    output: &Path,
    overwrite: bool,
) -> Result<(), String> {
    let file = std::fs::File::open(results_file)
        .map_err(|e| format!("{}: {e}", results_file.display()))?;
    let report: crushml::CrushResult = serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| format!("Invalid results file {}: {e}", results_file.display()))?;
    let name = variant.unwrap_or(&report.recommended_variant);
    let selected = report
        .variants
        .iter()
        .find(|v| v.variant == name)
        .ok_or_else(|| format!("Unknown variant '{name}'"))?;

    // Reports can move across platforms. Never embed a local path or arbitrary
    // report text in generated source.
    let artifact = selected
        .artifact
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_default();
    let safe = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    if !safe(name) || !safe(artifact) || matches!(artifact, "." | "..") {
        return Err("Invalid variant or artifact filename".into());
    }

    let onnx = is_onnx_path(Path::new(artifact));
    let languages = [Language::Rs, Language::Ts, Language::Py];
    let targets = lang
        .as_ref()
        .map(std::slice::from_ref)
        .unwrap_or(&languages);
    let mut files = Vec::new();
    for target in targets {
        let (filename, source) = match target {
            Language::Rs if onnx => ("infer.rs", generate_onnx_rust_snippet(artifact, name)),
            Language::Py if onnx => ("infer.py", generate_onnx_python_snippet(artifact)),
            Language::Rs => ("infer.rs", generate_rust_snippet(artifact, name)),
            Language::Py => ("infer.py", generate_python_snippet(artifact)),
            Language::Ts if onnx => ("infer.ts", generate_ts_bundle_snippet(artifact)),
            Language::Ts => {
                // ONNX Runtime Web requires a separately exported ONNX graph.
                let stem = artifact.strip_suffix(".safetensors").unwrap_or(artifact);
                (
                    "infer.ts",
                    generate_ts_bundle_snippet(&format!("{stem}.onnx")),
                )
            }
        };
        let path = output.join(filename);
        // Do not follow links, so that a dangling symlink also counts as existing.
        match std::fs::symlink_metadata(&path) {
            Ok(_) if !overwrite => {
                return Err(format!(
                    "{} already exists, choose another output directory or pass --overwrite",
                    path.display()
                ));
            }
            // Windows cannot rename over a read-only file, so reject it up front.
            Ok(meta) if !meta.is_file() || meta.permissions().readonly() => {
                return Err(format!(
                    "{} is not a writable regular file, --overwrite will not replace it",
                    path.display()
                ));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
        files.push((path, source));
    }

    std::fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;
    if overwrite {
        return replace_files(&files);
    }
    for (path, source) in files {
        crushml::engine::write_new_file(&path, source)?;
        println!("Wrote {}", path.display());
    }
    Ok(())
}

/// Write every file under a temporary name first, then rename each one over its
/// target. A failed write leaves the old files as they were. The renames happen
/// one at a time, so a failed rename can leave only some files replaced.
fn replace_files(files: &[(PathBuf, String)]) -> Result<(), String> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let fail = |path: &Path, e: std::io::Error| format!("Failed to write {}: {e}", path.display());
    let mut temps = Vec::new();
    let result = (|| {
        for (index, (path, source)) in files.iter().enumerate() {
            let temp =
                path.with_file_name(format!(".bundle-{}-{stamp}-{index}.tmp", process::id()));
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
                .map_err(|e| fail(path, e))?;
            temps.push(temp);
            file.write_all(source.as_bytes())
                .map_err(|e| fail(path, e))?;
        }
        for (temp, (path, _)) in temps.iter().zip(files) {
            std::fs::rename(temp, path).map_err(|e| fail(path, e))?;
            println!("Wrote {}", path.display());
        }
        Ok(())
    })();
    if result.is_err() {
        for temp in &temps {
            // Temporary files that were already renamed are gone.
            let _ = std::fs::remove_file(temp);
        }
    }
    result
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Bundle {
            results_file,
            variant,
            lang,
            output,
            overwrite,
        } => {
            if let Err(e) = bundle(&results_file, variant.as_deref(), lang, &output, overwrite) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        Commands::Completions { shell } => {
            let shell = match shell {
                CompletionShell::Bash => Shell::Bash,
                CompletionShell::Zsh => Shell::Zsh,
                CompletionShell::Fish => Shell::Fish,
                CompletionShell::Powershell => Shell::PowerShell,
            };
            generate(
                shell,
                &mut Cli::command(),
                "crushml",
                &mut std::io::stdout(),
            );
        }
        Commands::Info { json } => {
            let version = env!("CARGO_PKG_VERSION");
            let os = std::env::consts::OS;
            let arch = std::env::consts::ARCH;
            let rayon_threads = rayon::current_num_threads();

            if json {
                let info = serde_json::json!({
                    "version": version,
                    "os": os,
                    "arch": arch,
                    "rayon_threads": rayon_threads,
                });
                println!("{}", serde_json::to_string_pretty(&info).unwrap());
            } else {
                println!("crushml {version}");
                println!("OS: {os}");
                println!("Architecture: {arch}");
                println!("Rayon threads: {rayon_threads}");
            }
        }
        Commands::Doctor { json } => {
            let os = std::env::consts::OS;
            let arch = std::env::consts::ARCH;
            let simd_backend = active_simd_backend();
            let rayon_threads = rayon::current_num_threads();
            let (loopback_bind, loopback_bind_error) =
                match std::net::TcpListener::bind("127.0.0.1:0") {
                    Ok(listener) => {
                        drop(listener);
                        (true, None)
                    }
                    Err(error) => (false, Some(error.to_string())),
                };

            if json {
                let info = serde_json::json!({
                    "os": os,
                    "arch": arch,
                    "simd_backend": simd_backend,
                    "rayon_threads": rayon_threads,
                    "loopback_bind": loopback_bind,
                    "loopback_bind_error": loopback_bind_error,
                });
                println!("{}", serde_json::to_string_pretty(&info).unwrap());
            } else {
                println!("OS: {os}");
                println!("Architecture: {arch}");
                println!("SIMD backend: {simd_backend}");
                println!("Rayon threads: {rayon_threads}");
                match loopback_bind_error {
                    Some(error) => println!("Loopback HTTP bind: FAILED ({error})"),
                    None => println!("Loopback HTTP bind: OK"),
                }
            }
        }
        Commands::Run {
            model_path,
            output,
            format,
            gguf_types,
            max_drop,
            min_sqnr,
            int4_clip_search,
            skip_1d,
            block_size,
            keep_fp16,
            demo,
            threads,
            mmap,
            json,
            quiet,
            no_browser,
            ui,
            port,
        } => {
            if format != ExportFormat::Gguf && gguf_types.is_some() {
                eprintln!("Error: --gguf-types is only supported with --format gguf");
                process::exit(2);
            }
            if demo && mmap {
                eprintln!("Error: --mmap cannot be used with --demo");
                process::exit(2);
            }
            if !demo && model_path.is_none() {
                eprintln!("Error: provide a .safetensors path or pass --demo");
                process::exit(2);
            }
            if let Err(e) = validate_max_drop(max_drop) {
                eprintln!("Error: {e}");
                process::exit(2);
            }
            if threads == Some(0) {
                eprintln!("Error: --threads must be at least 1");
                process::exit(2);
            }
            if let Err(e) = validate_int4_block_size(block_size) {
                eprintln!("Error: {e}");
                process::exit(2);
            }
            let selected_gguf_types = if format == ExportFormat::Gguf {
                if ui {
                    eprintln!("Error: --ui is currently supported only for safetensors");
                    process::exit(2);
                }

                if max_drop != 0.015 {
                    eprintln!("Error: --max-drop is only supported for the safetensors sweep");
                    process::exit(2);
                }

                if min_sqnr.is_some() {
                    eprintln!("Error: --min-sqnr is only supported for the safetensors sweep");
                    process::exit(2);
                }

                if threads.is_some() {
                    eprintln!("Error: --threads is only supported for the safetensors sweep");
                    process::exit(2);
                }

                if mmap {
                    eprintln!("Error: --mmap is only supported for the safetensors sweep");
                    process::exit(2);
                }
                if block_size != INT4_BLOCK_SIZE {
                    eprintln!("Error: --block-size is only supported for the safetensors sweep");
                    process::exit(2);
                }
                if keep_fp16.is_some() {
                    eprintln!("Error: --keep-fp16 is only supported for the safetensors sweep");
                    process::exit(2);
                }

                match gguf_types.as_deref() {
                    Some(raw) => match parse_gguf_types(raw) {
                        Ok(types) => Some(types),
                        Err(error) => {
                            eprintln!("Error: {error}");
                            process::exit(2);
                        }
                    },
                    None => None,
                }
            } else {
                None
            };
            let model_path = if demo {
                model_path
            } else {
                let raw_path = model_path.expect("model_path is checked when !demo");
                match resolve_model_path(&raw_path) {
                    Ok(resolved) => Some(resolved),
                    Err(e) => {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    }
                }
            };
            let parsed_keep_fp16 = match keep_fp16.as_deref() {
                Some(raw) => match parse_keep_fp16(raw) {
                    Ok(patterns) => patterns,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        process::exit(2);
                    }
                },
                None => Vec::new(),
            };
            let cfg = CrushConfig {
                model_path,
                output_dir: output,
                max_cosine_drop: max_drop,
                int4_clip_search,
                skip_1d,
                int4_block_size: block_size,
                keep_fp16: parsed_keep_fp16,
                demo,
                seed: 42,
            };
            if format == ExportFormat::Gguf {
                let result = match selected_gguf_types.as_deref() {
                    Some(types) => run_gguf_export_with_types(&cfg, types),
                    None => run_gguf_export(&cfg),
                };
                let result = match result {
                    Ok(result) => result,
                    Err(error) => {
                        eprintln!("Error: {error}");
                        process::exit(1);
                    }
                };

                if json {
                    println!("{}", serde_json::to_string_pretty(&result).unwrap());
                } else if !quiet {
                    println!("GGUF export: {} tensors", result.tensor_count);
                    for artifact in result.artifacts {
                        println!(
                            "{}: {} bytes | cosine {:.6} | max_abs_diff {:.6} ({})",
                            artifact.quantization,
                            artifact.size_bytes,
                            artifact.cosine_similarity,
                            artifact.max_abs_diff,
                            artifact.path
                        );
                    }
                }

                return;
            }

            let run_sweep = || {
                if mmap {
                    // SAFETY: The CLI cannot enforce OS-level immutability of arbitrary
                    // user-supplied paths across platforms. Passing `--mmap` explicitly
                    // accepts the documented contract that the input file (or every shard
                    // referenced by a sharded index) will not be modified or truncated
                    // externally while `crushml` runs; use the default streaming reader
                    // otherwise.
                    unsafe { run_crush_mmap(&cfg) }
                } else {
                    run_crush(&cfg)
                }
            };
            let result = match threads {
                Some(count) => rayon::ThreadPoolBuilder::new()
                    .num_threads(count)
                    .build()
                    .map_err(|e| format!("Cannot create Rayon thread pool: {e}"))
                    .and_then(|pool| pool.install(run_sweep)),
                None => run_sweep(),
            };
            let res = match result {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&res).unwrap());
            } else if !quiet {
                println!(
                    "crushml ({}) — {} tensors, {} params",
                    res.backend,
                    res.tensor_count,
                    format_params(res.total_params)
                );
                if let Some(count) = res.rayon_threads {
                    println!("Rayon threads: {count}");
                }
                if !res.keep_fp16_patterns.is_empty() {
                    let noun = if res.fp16_kept_tensors.len() == 1 {
                        "tensor"
                    } else {
                        "tensors"
                    };
                    println!(
                        "Keep FP16: {} ({} {noun} kept in F16 for INT8/INT4)",
                        res.keep_fp16_patterns.join(", "),
                        res.fp16_kept_tensors.len()
                    );
                }
                println!(
                    "{:<14} {:<10} {:>11} {:>8} {:>10} {:>10} {:>10} {:>8} {:>9}",
                    "Variant",
                    "DType",
                    "Size",
                    "Saved",
                    "CosineSim",
                    "SQNR (dB)",
                    "RMSE",
                    "Flips",
                    "p50(ms)"
                );
                println!("{}", "-".repeat(98));
                for v in &res.variants {
                    let star = if v.variant == res.recommended_variant {
                        "*"
                    } else {
                        " "
                    };
                    println!(
                        "{}{:<13} {:<10} {:>11} {:>7.1}% {:>10.6} {:>10} {:>10} {:>8} {:>9.4}",
                        star,
                        v.variant,
                        v.dtype,
                        format_bytes_kb(v.size_kb),
                        v.size_reduction_pct,
                        v.cosine_sim,
                        v.sqnr_db
                            .map_or_else(|| "N/A".to_string(), |n| format!("{n:.2}")),
                        v.rmse
                            .map_or_else(|| "N/A".to_string(), |n| format!("{n:.6}")),
                        v.flipped_samples,
                        v.p50_ms
                    );
                }
                println!(
                    "\nRecommended: {} | {} -> {} ({:.2}x smaller)\nArtifact: {}",
                    res.recommended_variant,
                    format_bytes_kb(res.baseline_size_kb),
                    format_bytes_kb(res.best_size_kb),
                    res.compression_ratio,
                    res.best_artifact_path
                );
            }
            // Checked last, so a failing run still writes its files and output.
            if let Some(limit) = min_sqnr {
                let sqnr_db = res
                    .variants
                    .iter()
                    .find(|v| v.variant == res.recommended_variant)
                    .and_then(|v| v.sqnr_db);
                if let Err(e) = check_min_sqnr(&res.recommended_variant, sqnr_db, limit) {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
            if ui {
                if let Err(e) = serve_dashboard_with_output(
                    PathBuf::from(&res.results_path).as_path(),
                    port,
                    !no_browser,
                    quiet || json,
                ) {
                    eprintln!("Server error: {e}");
                    process::exit(1);
                }
            }
        }
        Commands::Dequant {
            input,
            output,
            block_size,
            strip_metadata,
            json,
        } => {
            let summary = match dequantize_safetensors_with_options(
                &input,
                &output,
                block_size,
                strip_metadata,
            ) {
                Ok(summary) => summary,
                Err(error) => {
                    eprintln!("Error: {error}");
                    process::exit(1);
                }
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            } else {
                println!(
                    "Dequantized {} -> {} ({} -> {} tensors, {} bytes)",
                    summary.input_path,
                    summary.output_path,
                    summary.input_tensors,
                    summary.output_tensors,
                    summary.bytes_written
                );
                println!(
                    "  F16: {} | INT8: {} | INT4 (block_size={}): {} | passthrough: {}",
                    summary.dequantized_fp16,
                    summary.dequantized_int8,
                    summary.block_size,
                    summary.dequantized_int4,
                    summary.passthrough
                );
            }
        }
        Commands::Quantize {
            input,
            precision,
            output,
        } => match quantize_checkpoint(&input, &precision, &output) {
            Ok(size_bytes) => println!(
                "{precision}: {} ({})",
                output.display(),
                format_bytes_kb(size_bytes as f64 / 1024.0)
            ),
            Err(e) => {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        },
        Commands::Inspect {
            model_path,
            sort,
            top,
            strict,
            estimate,
            block_size,
            json,
        } => {
            let sort = InspectSort::from(sort);
            if strict {
                let report = inspect_safetensors_strict_with_options(&model_path, sort, top)
                    .unwrap_or_else(|e| {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    });
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report)
                            .expect("serialize strict inspect summary")
                    );
                } else {
                    print_inspect_text(&model_path, &report.summary, sort);
                    print_inspect_health(&report.health);
                }
                if !report.health.passed {
                    // Preserve the requested report before returning a failed preflight status.
                    let _ = std::io::stdout().flush();
                    process::exit(1);
                }
            } else if estimate {
                let footprint =
                    estimate_sweep_footprint(&model_path, block_size.unwrap_or(INT4_BLOCK_SIZE))
                        .unwrap_or_else(|e| {
                            eprintln!("Error: {e}");
                            process::exit(1);
                        });
                let summary = inspect_safetensors_with_options(&model_path, sort, top)
                    .unwrap_or_else(|e| {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    });
                if json {
                    let mut report =
                        serde_json::to_value(&summary).expect("serialize inspect summary");
                    report["estimate"] =
                        serde_json::to_value(&footprint).expect("serialize footprint");
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).expect("serialize inspect estimate")
                    );
                } else {
                    print_inspect_text(&model_path, &summary, sort);
                    print_inspect_estimate(&footprint);
                }
            } else {
                let summary = inspect_safetensors_with_options(&model_path, sort, top)
                    .unwrap_or_else(|e| {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    });
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&summary).expect("serialize inspect summary")
                    );
                } else {
                    print_inspect_text(&model_path, &summary, sort);
                }
            }
        }
        Commands::Diff {
            baseline,
            candidate,
            json,
            only_changed,
            summary_only,
            min_cosine,
            max_abs,
            strict,
        } => {
            let rows = diff_checkpoints(&baseline, &candidate).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                process::exit(1);
            });
            // Filter only the display, since hidden rows can still fail a metric check.
            let visible = rows
                .iter()
                .filter(|row| !only_changed || !row.is_identical());
            if summary_only {
                let summary = DiffSummary::from_rows(&rows);
                if json {
                    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
                } else {
                    println!("Total: {}", summary.total);
                    println!("Matched: {}", summary.matched);
                    println!("Identical: {}", summary.identical);
                    println!("Changed: {}", summary.changed);
                    println!("Missing in baseline: {}", summary.missing_in_baseline);
                    println!("Missing in candidate: {}", summary.missing_in_candidate);
                    println!("Dtype changed: {}", summary.dtype_changed);
                    let cosine = summary.worst_cosine.map(|v| format!("{v:.6}"));
                    let max_diff = summary.max_abs_diff.map(|v| format!("{v:.5e}"));
                    println!("Worst cosine: {}", cosine.as_deref().unwrap_or("N/A"));
                    println!("Max abs diff: {}", max_diff.as_deref().unwrap_or("N/A"));
                }
            } else if json {
                let output: Vec<_> = visible.collect();
                println!("{}", serde_json::to_string_pretty(&output).unwrap());
            } else {
                println!(
                    "{:<20} {:<12} {:>12} {:>10} {:>12} {:>10} {:>12}  Tensor",
                    "Status",
                    "DType",
                    "Delta(bytes)",
                    "CosineSim",
                    "MaxAbsDiff",
                    "SQNR (dB)",
                    "RMSE"
                );
                for row in visible {
                    let dtype = format!(
                        "{} -> {}",
                        row.baseline_dtype.unwrap_or("-"),
                        row.candidate_dtype.unwrap_or("-")
                    );
                    let cosine = row.cosine_similarity.map(|v| format!("{v:.6}"));
                    let max_diff = row.max_abs_diff.map(|v| format!("{v:.5e}"));
                    let sqnr = row.sqnr_db.map(|v| format!("{v:.2}"));
                    let rmse = row.rmse.map(|v| format!("{v:.5e}"));
                    let note = row.reason.map(|r| format!(" ({r})")).unwrap_or_default();
                    println!(
                        "{:<20} {dtype:<12} {:>+12} {:>10} {:>12} {:>10} {:>12}  {}{note}",
                        row.status,
                        row.size_delta_bytes,
                        cosine.as_deref().unwrap_or("N/A"),
                        max_diff.as_deref().unwrap_or("N/A"),
                        sqnr.as_deref().unwrap_or("N/A"),
                        rmse.as_deref().unwrap_or("N/A"),
                        row.name,
                    );
                }
            }
            if min_cosine.is_some() || max_abs.is_some() || strict {
                let violations = diff_check_violations(&rows, min_cosine, max_abs, strict);
                if !violations.is_empty() {
                    eprintln!(
                        "Error: diff checks failed ({} violation(s)):",
                        violations.len()
                    );
                    for violation in violations {
                        eprintln!("  {violation}");
                    }
                    process::exit(1);
                }
            }
        }
        Commands::Bench {
            size_mb,
            iters,
            json,
        } => {
            if let Err(e) = validate_bench_args(size_mb, iters) {
                eprintln!("Error: {e}");
                process::exit(2);
            }

            let num_elems = size_mb * 1024 * 1024 / std::mem::size_of::<f32>();
            let cols = 256usize;
            let rows = (num_elems / cols).max(1);
            let actual_elems = rows * cols;
            let shape = [rows, cols];
            let weights: Vec<f32> = (0..actual_elems)
                .map(|i| (((i % 1024) as f32) - 512.0) * 0.002)
                .collect();
            let simd_backend = active_simd_backend();

            let results = vec![
                run_bench_variant(
                    "fp16",
                    size_mb,
                    iters,
                    || quantize_fp16_bytes(&weights),
                    |enc| {
                        std::hint::black_box(dequantize_fp16_bytes(enc));
                    },
                ),
                run_bench_variant(
                    "int8_tensor",
                    size_mb,
                    iters,
                    || quantize_int8_symmetric(&weights, &shape, false),
                    |enc| {
                        std::hint::black_box(dequantize_int8(enc, &shape));
                    },
                ),
                run_bench_variant(
                    "int8_channel",
                    size_mb,
                    iters,
                    || quantize_int8_symmetric(&weights, &shape, true),
                    |enc| {
                        std::hint::black_box(dequantize_int8(enc, &shape));
                    },
                ),
                run_bench_variant(
                    "int4_packed",
                    size_mb,
                    iters,
                    || quantize_int4_packed(&weights, 32),
                    |enc| {
                        std::hint::black_box(dequantize_int4_packed(enc, 32));
                    },
                ),
            ];

            if json {
                let report = serde_json::json!({
                    "simd_backend": simd_backend,
                    "size_mb": size_mb,
                    "iters": iters,
                    "results": results,
                });
                println!("{}", serde_json::to_string_pretty(&report).unwrap());
            } else {
                println!("crushml bench — {size_mb} MiB FP32, {iters} iters, SIMD: {simd_backend}");
                println!(
                    "{:<14} {:>12} {:>12} {:>12} {:>12}",
                    "Variant", "Enc(MB/s)", "Enc p50(ms)", "Dec(MB/s)", "Dec p50(ms)"
                );
                println!("{}", "-".repeat(66));
                for r in &results {
                    println!(
                        "{:<14} {:>12.2} {:>12.4} {:>12.2} {:>12.4}",
                        r["variant"].as_str().unwrap_or(""),
                        r["encode_mb_s"].as_f64().unwrap_or(0.0),
                        r["encode_p50_ms"].as_f64().unwrap_or(0.0),
                        r["decode_mb_s"].as_f64().unwrap_or(0.0),
                        r["decode_p50_ms"].as_f64().unwrap_or(0.0),
                    );
                }
            }
        }
        Commands::Ui {
            results_file,
            port,
            no_browser,
        } => {
            if let Err(e) = serve_dashboard(&results_file, port, !no_browser) {
                eprintln!("Server error: {e}");
                process::exit(1);
            }
        }
        Commands::Eval {
            model_dir,
            corpus,
            queries,
            variant,
            min_recall,
            pooling,
            batch_size,
            int4_clip_search,
            json,
            markdown,
        } => {
            #[cfg(not(feature = "eval"))]
            {
                let _ = (
                    model_dir,
                    corpus,
                    queries,
                    variant,
                    min_recall,
                    pooling,
                    batch_size,
                    int4_clip_search,
                    json,
                    markdown,
                );
                eprintln!(
                    "Error: `crushml eval` requires the optional `eval` feature. Rebuild with `cargo build --features eval` or run `cargo run --features eval -- eval <MODEL_DIR> --corpus <CORPUS_TXT> --queries <QUERIES_TXT>`."
                );
                process::exit(1);
            }
            #[cfg(feature = "eval")]
            {
                use crushml::eval::{
                    evaluate_retrieval, read_non_empty_lines, EvalConfig, EvalVariant,
                    PoolingStrategy,
                };
                use std::str::FromStr;

                if let Some(threshold) = min_recall {
                    if let Err(e) = validate_min_recall(threshold) {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    }
                }
                let pooling_strategy = match PoolingStrategy::from_str(&pooling) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    }
                };
                let selected_variant = match variant {
                    Some(v) => match EvalVariant::from_str(&v) {
                        Ok(parsed) => Some(parsed),
                        Err(e) => {
                            eprintln!("Error: {e}");
                            process::exit(1);
                        }
                    },
                    None => None,
                };
                let corpus_lines = match read_non_empty_lines(&corpus, "Corpus") {
                    Ok(lines) => lines,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    }
                };
                let query_lines = match read_non_empty_lines(&queries, "Queries") {
                    Ok(lines) => lines,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    }
                };
                let config = EvalConfig {
                    pooling: pooling_strategy,
                    batch_size,
                    int4_clip_search,
                    ..EvalConfig::default()
                };
                let report = match evaluate_retrieval(
                    &model_dir,
                    &corpus_lines,
                    &query_lines,
                    selected_variant,
                    &config,
                    min_recall,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    }
                };

                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).expect("serialize eval report")
                    );
                } else if markdown {
                    print!("{}", report.markdown());
                } else {
                    print_eval_text(&report);
                }

                if !report.passed {
                    let failing: Vec<String> = report
                        .failing_variants
                        .iter()
                        .map(ToString::to_string)
                        .collect();
                    eprintln!(
                        "Error: {} below --min-recall {:.4} for variant(s): {}",
                        report.metric_label,
                        report.min_recall.unwrap_or(0.0),
                        failing.join(", ")
                    );
                    process::exit(1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{check_min_sqnr, parse_min_sqnr, validate_max_drop, validate_min_recall};

    #[test]
    fn min_sqnr_accepts_any_finite_number() {
        assert_eq!(parse_min_sqnr("30"), Ok(30.0));
        assert_eq!(parse_min_sqnr("-12.5"), Ok(-12.5));
        assert_eq!(parse_min_sqnr("0"), Ok(0.0));
    }

    #[test]
    fn min_sqnr_rejects_non_finite_and_non_numbers() {
        for value in ["NaN", "inf", "-inf", "infinity", "1e999", "", "30dB"] {
            assert!(parse_min_sqnr(value).is_err(), "{value}");
        }
    }

    #[test]
    fn min_sqnr_fails_only_a_finite_value_below_the_limit() {
        assert!(check_min_sqnr("int8", Some(30.0), 29.0).is_ok());
        assert!(check_min_sqnr("int8", Some(30.0), 30.0).is_ok());
        assert!(check_min_sqnr("fp32_baseline", None, 1000.0).is_ok());
        assert!(check_min_sqnr("int8", Some(f64::NEG_INFINITY), 0.0).is_ok());
        assert!(check_min_sqnr("int8", Some(-5.0), -10.0).is_ok());
        let error = check_min_sqnr("int8", Some(-5.0), -1.0).unwrap_err();
        assert!(error.contains("int8") && error.contains("-5 dB") && error.contains("-1 dB"));
    }

    #[test]
    fn max_drop_accepts_values_in_range() {
        assert!(validate_max_drop(0.0).is_ok());
        assert!(validate_max_drop(0.015).is_ok());
        assert!(validate_max_drop(1.0).is_ok());
    }

    #[test]
    fn max_drop_rejects_values_outside_range_and_nan() {
        assert!(validate_max_drop(-0.1).is_err());
        assert!(validate_max_drop(1.1).is_err());
        assert!(validate_max_drop(f64::NAN).is_err());
    }

    #[test]
    fn min_recall_accepts_values_in_range() {
        assert!(validate_min_recall(0.0).is_ok());
        assert!(validate_min_recall(0.85).is_ok());
        assert!(validate_min_recall(1.0).is_ok());
    }

    #[test]
    fn min_recall_rejects_values_outside_range_and_non_finite() {
        assert!(validate_min_recall(-0.01).is_err());
        assert!(validate_min_recall(1.01).is_err());
        assert!(validate_min_recall(f64::NAN).is_err());
        assert!(validate_min_recall(f64::INFINITY).is_err());
        assert!(validate_min_recall(f64::NEG_INFINITY).is_err());
    }
}
