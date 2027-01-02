//! CLI entrypoint for `crushml`.

use std::path::{Path, PathBuf};
use std::process;

use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use clap_complete::{generate, Shell};
use crushml::codegen::{
    generate_python_snippet, generate_rust_snippet, generate_ts_bundle_snippet,
};
use crushml::dequant::{dequantize_safetensors, DEFAULT_INT4_BLOCK_SIZE};
use crushml::diff::diff_checkpoints;
use crushml::engine::{
    format_bytes_kb, format_params, run_crush, run_crush_mmap, run_gguf_export,
    validate_int4_block_size, CrushConfig, INT4_BLOCK_SIZE,
};
use crushml::quantize::{
    active_simd_backend, dequantize_fp16_bytes, dequantize_int4_packed, dequantize_int8,
    quantize_fp16_bytes, quantize_int4_packed, quantize_int8_symmetric,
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
        /// Destination for new files. Existing files are never overwritten.
        #[arg(short, long, default_value = ".", value_name = "DIR")]
        output: PathBuf,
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
    /// Quantize a .safetensors model (or --demo) across FP32, FP16, INT8, and INT4.
    Run {
        /// Path to a .safetensors file, a sharded checkpoint directory, or its .index.json (omit when passing --demo).
        model_path: Option<PathBuf>,
        /// Output directory for compressed artifacts and reports.
        #[arg(short, long, default_value = ".crushml")]
        output: PathBuf,
        /// Output artifact format.
        #[arg(long, value_enum, default_value = "safetensors")]
        format: ExportFormat,
        /// Maximum allowed cosine similarity drop when auto-selecting the winner.
        #[arg(long, default_value_t = 0.015)]
        max_drop: f64,
        /// Search INT4 per-block clipping ratios (0.85, 0.90, 0.95, 1.0) to minimize MSE.
        #[arg(long)]
        int4_clip_search: bool,
        /// Block size for packed INT4 quantization (power of two >= 8).
        #[arg(long, default_value_t = INT4_BLOCK_SIZE)]
        block_size: usize,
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
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Compare two .safetensors checkpoints tensor by tensor.
    Diff {
        /// Original .safetensors checkpoint.
        baseline: PathBuf,
        /// Checkpoint to compare against the baseline.
        candidate: PathBuf,
        /// Emit machine-readable JSON to stdout.
        #[arg(long)]
        json: bool,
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
}

fn validate_max_drop(max_drop: f64) -> Result<(), String> {
    if (0.0..=1.0).contains(&max_drop) {
        Ok(())
    } else {
        Err("--max-drop must be between 0.0 and 1.0".to_string())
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

    let languages = [Language::Rs, Language::Ts, Language::Py];
    let targets = lang
        .as_ref()
        .map(std::slice::from_ref)
        .unwrap_or(&languages);
    let mut files = Vec::new();
    for target in targets {
        let (filename, source) = match target {
            Language::Rs => ("infer.rs", generate_rust_snippet(artifact, name)),
            Language::Py => ("infer.py", generate_python_snippet(artifact)),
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
        if path.exists() {
            return Err(format!(
                "{} already exists, choose another output directory",
                path.display()
            ));
        }
        files.push((path, source));
    }

    std::fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;
    for (path, source) in files {
        crushml::engine::write_new_file(&path, source)?;
        println!("Wrote {}", path.display());
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Bundle {
            results_file,
            variant,
            lang,
            output,
        } => {
            if let Err(e) = bundle(&results_file, variant.as_deref(), lang, &output) {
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
            max_drop,
            int4_clip_search,
            block_size,
            demo,
            threads,
            mmap,
            json,
            quiet,
            no_browser,
            ui,
            port,
        } => {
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
            let cfg = CrushConfig {
                model_path,
                output_dir: output,
                max_cosine_drop: max_drop,
                int4_clip_search,
                int4_block_size: block_size,
                demo,
                seed: 42,
            };
            if format == ExportFormat::Gguf {
                if ui {
                    eprintln!("Error: --ui is currently supported only for safetensors");
                    process::exit(2);
                }

                if max_drop != 0.015 {
                    eprintln!("Error: --max-drop is only supported for the safetensors sweep");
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

                let result = match run_gguf_export(&cfg) {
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
                println!(
                    "{:<14} {:<10} {:>11} {:>8} {:>10} {:>8} {:>9}",
                    "Variant", "DType", "Size", "Saved", "CosineSim", "Flips", "p50(ms)"
                );
                println!("{}", "-".repeat(76));
                for v in &res.variants {
                    let star = if v.variant == res.recommended_variant {
                        "*"
                    } else {
                        " "
                    };
                    println!(
                        "{}{:<13} {:<10} {:>11} {:>7.1}% {:>10.6} {:>8} {:>9.4}",
                        star,
                        v.variant,
                        v.dtype,
                        format_bytes_kb(v.size_kb),
                        v.size_reduction_pct,
                        v.cosine_sim,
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
            json,
        } => {
            let summary = match dequantize_safetensors(&input, &output, block_size) {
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
        Commands::Diff {
            baseline,
            candidate,
            json,
        } => {
            let rows = diff_checkpoints(&baseline, &candidate).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                process::exit(1);
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&rows).unwrap());
            } else {
                println!(
                    "{:<20} {:<12} {:>12} {:>10} {:>12}  Tensor",
                    "Status", "DType", "Delta(bytes)", "CosineSim", "MaxAbsDiff"
                );
                for row in rows {
                    let dtype = format!(
                        "{} -> {}",
                        row.baseline_dtype.unwrap_or("-"),
                        row.candidate_dtype.unwrap_or("-")
                    );
                    let cosine = row.cosine_similarity.map(|v| format!("{v:.6}"));
                    let max_diff = row.max_abs_diff.map(|v| format!("{v:.5e}"));
                    let note = row.reason.map(|r| format!(" ({r})")).unwrap_or_default();
                    println!(
                        "{:<20} {dtype:<12} {:>+12} {:>10} {:>12}  {}{note}",
                        row.status,
                        row.size_delta_bytes,
                        cosine.as_deref().unwrap_or("N/A"),
                        max_diff.as_deref().unwrap_or("N/A"),
                        row.name,
                    );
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
    }
}

#[cfg(test)]
mod tests {
    use super::validate_max_drop;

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
}
