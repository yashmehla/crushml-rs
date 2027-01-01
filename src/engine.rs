//! Multi-threaded Rust quantization sweep, benchmarking, and artifact bundling engine.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::codegen::{generate_rust_snippet, generate_ts_web_snippet};
use crate::quantize::{
    cosine_similarity, dequantize_fp16_bytes, dequantize_int4_packed, dequantize_int8,
    max_abs_diff, quantize_fp16_bytes, quantize_int4_packed, quantize_int8_symmetric,
};
use crate::safetensors::{read_safetensors, write_safetensors, DType, TensorData};

/// Configuration for a `crushml` quantization sweep.
#[derive(Debug, Clone)]
pub struct CrushConfig {
    pub model_path: Option<PathBuf>,
    pub output_dir: PathBuf,
    pub max_cosine_drop: f64,
    pub demo: bool,
    pub seed: u64,
}

impl Default for CrushConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            output_dir: PathBuf::from(".crushml"),
            max_cosine_drop: 0.015,
            demo: false,
            seed: 42,
        }
    }
}

/// Per-precision compression benchmark metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantReport {
    pub variant: String,
    pub dtype: String,
    pub size_kb: f64,
    pub size_reduction_pct: f64,
    pub accuracy: Option<f64>,
    pub accuracy_delta: Option<f64>,
    pub cosine_sim: f64,
    pub max_abs_diff: f64,
    pub flipped_samples: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub artifact: String,
}

/// Full output summary for a compression run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrushResult {
    pub run_id: String,
    pub source_model: String,
    pub backend: String,
    pub tensor_count: usize,
    pub total_params: usize,
    pub recommended_variant: String,
    pub baseline_size_kb: f64,
    pub best_size_kb: f64,
    pub compression_ratio: f64,
    pub variants: Vec<VariantReport>,
    pub flips: Vec<FlipRecord>,
    pub output_dir: String,
    pub best_artifact_path: String,
    pub rust_snippet_path: String,
    pub ts_snippet_path: String,
    pub report_path: String,
    pub results_path: String,
}

/// Sample prediction flip details.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlipRecord {
    pub sample_id: usize,
    pub baseline_pred: usize,
    pub compressed_pred: usize,
    pub variant: String,
}

#[derive(Clone)]
struct DecodedTensor {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

enum ParsedTensor {
    Float(DecodedTensor),
    Passthrough(TensorData),
}

fn lcg_next(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    let bits = ((*state >> 32) as u32) as f32 / (u32::MAX as f32);
    (bits - 0.5) * 2.0
}

fn generate_demo_tensors(seed: u64) -> Vec<TensorData> {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let specs = [
        ("layer1.weight", vec![256, 64]),
        ("layer1.bias", vec![256]),
        ("layer2.weight", vec![128, 256]),
        ("layer2.bias", vec![128]),
        ("head.weight", vec![8, 128]),
        ("head.bias", vec![8]),
    ];

    specs
        .into_iter()
        .map(|(name, shape)| {
            let n: usize = shape.iter().product();
            let scale = if name.ends_with(".bias") { 0.05 } else { 0.18 };
            let vals: Vec<f32> = (0..n).map(|_| lcg_next(&mut rng) * scale).collect();
            TensorData::from_f32(name, shape, &vals)
        })
        .collect()
}

fn mlp_forward(inputs: &[Vec<f32>], decoded: &[DecodedTensor]) -> Vec<Vec<f32>> {
    // Expects pairs of (weight [out, in], bias [out]) in layer order
    let mut layers: Vec<(&[f32], &[f32], usize, usize)> = Vec::new();
    let mut idx = 0;
    while idx + 1 < decoded.len() {
        let w = &decoded[idx];
        let b = &decoded[idx + 1];
        if w.shape.len() == 2 && b.shape.len() == 1 && w.shape[0] == b.shape[0] {
            layers.push((&w.values, &b.values, w.shape[0], w.shape[1]));
            idx += 2;
        } else {
            idx += 1;
        }
    }
    if layers.is_empty() {
        return Vec::new();
    }

    inputs
        .par_iter()
        .map(|x| {
            let mut h = x.clone();
            for (l_idx, &(w, b, out_d, in_d)) in layers.iter().enumerate() {
                if h.len() != in_d {
                    return Vec::new();
                }
                let mut next = Vec::with_capacity(out_d);
                for o in 0..out_d {
                    let row = &w[o * in_d..(o + 1) * in_d];
                    let mut sum = b[o];
                    for (&wi, &xi) in row.iter().zip(h.iter()) {
                        sum += wi * xi;
                    }
                    if l_idx + 1 < layers.len() {
                        sum = sum.max(0.0);
                    }
                    next.push(sum);
                }
                h = next;
            }
            h
        })
        .collect()
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn measure_latency<F: Fn()>(runs: usize, f: F) -> (f64, f64) {
    f();
    let mut times = Vec::with_capacity(runs.max(5));
    for _ in 0..runs.max(5) {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = times[times.len() / 2];
    let p95_idx = ((times.len() as f64) * 0.95).floor() as usize;
    let p95 = times[p95_idx.min(times.len() - 1)];
    (round4(p50), round4(p95))
}

fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 10_000.0).round() / 10_000.0
}

fn round6(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 1_000_000.0).round() / 1_000_000.0
}

/// Format a size in kilobytes human-readably as KB, MB, or GB.
pub fn format_bytes_kb(size_kb: f64) -> String {
    if size_kb >= 1024.0 * 1024.0 {
        format!("{:.2} GB", size_kb / (1024.0 * 1024.0))
    } else if size_kb >= 1024.0 {
        format!("{:.2} MB", size_kb / 1024.0)
    } else {
        format!("{size_kb:.2} KB")
    }
}

/// Format a parameter count human-readably using K, M, or B suffixes.
pub fn format_params(params: usize) -> String {
    if params >= 1_000_000_000 {
        format!("{:.2}B", params as f64 / 1_000_000_000.0)
    } else if params >= 1_000_000 {
        format!("{:.2}M", params as f64 / 1_000_000.0)
    } else if params >= 1_000 {
        format!("{:.2}K", params as f64 / 1_000.0)
    } else {
        params.to_string()
    }
}

fn make_run_id() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format!("run-{secs}")
}

/// Execute the Rust quantization & benchmarking sweep.
pub fn run_crush(config: &CrushConfig) -> Result<CrushResult, String> {
    let run_id = make_run_id();
    let run_dir = config.output_dir.join(&run_id);
    fs::create_dir_all(&run_dir).map_err(|e| format!("Cannot create output dir: {e}"))?;

    let (source_label, raw_tensors) = if config.demo {
        (
            "demo_mlp_safetensors (64-256-128-8)".to_string(),
            generate_demo_tensors(config.seed),
        )
    } else {
        let p = config
            .model_path
            .as_ref()
            .ok_or_else(|| "Provide a .safetensors path or pass --demo".to_string())?;
        (p.display().to_string(), read_safetensors(p)?)
    };

    if raw_tensors.is_empty() {
        return Err("Input file contains 0 tensors.".into());
    }

    let parsed: Vec<ParsedTensor> = raw_tensors
        .par_iter()
        .map(|t| {
            if t.dtype.is_float() {
                let values = t.to_f32()?;
                Ok(ParsedTensor::Float(DecodedTensor {
                    name: t.name.clone(),
                    shape: t.shape.clone(),
                    values,
                }))
            } else {
                Ok(ParsedTensor::Passthrough(t.clone()))
            }
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut decoded: Vec<DecodedTensor> = Vec::new();
    let mut passthrough: Vec<TensorData> = Vec::new();
    for item in parsed {
        match item {
            ParsedTensor::Float(d) => decoded.push(d),
            ParsedTensor::Passthrough(p) => passthrough.push(p),
        }
    }
    if decoded.is_empty() {
        return Err("Input file contains no floating-point weight tensors.".into());
    }

    let total_params: usize = decoded.iter().map(|t| t.values.len()).sum::<usize>()
        + passthrough.iter().map(|t| t.numel()).sum::<usize>();

    // Baseline FP32 safetensors (or original file size when non-demo)
    let mut fp32_tensors: Vec<TensorData> = decoded
        .iter()
        .map(|t| TensorData::from_f32(&t.name, t.shape.clone(), &t.values))
        .collect();
    fp32_tensors.extend(passthrough.iter().cloned());
    let fp32_path = run_dir.join("model_fp32.safetensors");
    let fp32_bytes = write_safetensors(&fp32_path, &fp32_tensors, None)?;
    let baseline_kb = if let Some(p) = &config.model_path {
        round2(fs::metadata(p).map(|m| m.len()).unwrap_or(fp32_bytes) as f64 / 1024.0)
    } else {
        round2(fp32_bytes as f64 / 1024.0)
    };

    // Optional demo forward-pass probe if tensors form an MLP
    let in_dim = decoded
        .first()
        .and_then(|t| {
            if t.shape.len() == 2 {
                Some(t.shape[1])
            } else {
                None
            }
        })
        .unwrap_or(64);
    let mut rng = config.seed ^ 0xA5A5_5A5A_1234_5678;
    let probe_inputs: Vec<Vec<f32>> = (0..128)
        .map(|_| (0..in_dim).map(|_| lcg_next(&mut rng)).collect())
        .collect();
    let base_logits = mlp_forward(&probe_inputs, &decoded);
    let has_mlp_eval = !base_logits.is_empty() && !base_logits[0].is_empty();
    let base_preds: Vec<usize> = base_logits.iter().map(|l| argmax(l)).collect();

    let mut variants = Vec::new();
    let mut best_flips: Vec<FlipRecord> = Vec::new();
    let mut variant_artifacts: BTreeMap<String, PathBuf> = BTreeMap::new();

    let flat_base: Vec<f32> = decoded
        .iter()
        .flat_map(|t| t.values.iter().copied())
        .collect();

    // Helper closure to evaluate a reconstructed tensor list
    let mut record_variant = |name: &str,
                              dtype_label: &str,
                              artifact_path: PathBuf,
                              size_bytes: u64,
                              recon: Vec<DecodedTensor>,
                              work_fn: &dyn Fn()| {
        let kb = round2(size_bytes as f64 / 1024.0);
        let saved = round2((1.0 - (kb / baseline_kb.max(1e-6))) * 100.0);
        let flat_recon: Vec<f32> = recon
            .iter()
            .flat_map(|t| t.values.iter().copied())
            .collect();
        let cos = round6(cosine_similarity(&flat_base, &flat_recon));
        let mad = round6(max_abs_diff(&flat_base, &flat_recon));

        let (p50, p95) = measure_latency(12, work_fn);

        let (acc, acc_delta, flips_cnt, flips) = if has_mlp_eval {
            let logits = mlp_forward(&probe_inputs, &recon);
            let preds: Vec<usize> = logits.iter().map(|l| argmax(l)).collect();
            let mut match_cnt = 0usize;
            let mut flip_list = Vec::new();
            for (i, (&bp, &cp)) in base_preds.iter().zip(preds.iter()).enumerate() {
                if bp == cp {
                    match_cnt += 1;
                } else if flip_list.len() < 25 {
                    flip_list.push(FlipRecord {
                        sample_id: i,
                        baseline_pred: bp,
                        compressed_pred: cp,
                        variant: name.to_string(),
                    });
                }
            }
            let agreement = match_cnt as f64 / base_preds.len().max(1) as f64;
            let fl_cnt = base_preds.len() - match_cnt;
            (
                Some(round4(agreement)),
                Some(round4(agreement - 1.0)),
                fl_cnt,
                flip_list,
            )
        } else {
            (None, None, 0, Vec::new())
        };

        if !flips.is_empty() && best_flips.is_empty() {
            best_flips = flips;
        }
        variant_artifacts.insert(name.to_string(), artifact_path.clone());
        variants.push(VariantReport {
            variant: name.to_string(),
            dtype: dtype_label.to_string(),
            size_kb: kb,
            size_reduction_pct: saved,
            accuracy: acc,
            accuracy_delta: acc_delta,
            cosine_sim: cos,
            max_abs_diff: mad,
            flipped_samples: flips_cnt,
            p50_ms: p50,
            p95_ms: p95,
            artifact: artifact_path.display().to_string(),
        });
    };

    // 1. FP32 baseline
    record_variant(
        "fp32_baseline",
        "F32",
        fp32_path.clone(),
        fp32_bytes,
        decoded
            .iter()
            .map(|t| DecodedTensor {
                name: t.name.clone(),
                shape: t.shape.clone(),
                values: t.values.clone(),
            })
            .collect(),
        &|| {
            if has_mlp_eval {
                let _ = mlp_forward(&probe_inputs, &decoded);
            } else {
                let s: f32 = fp32_tensors
                    .par_iter()
                    .filter(|t| t.dtype == DType::F32)
                    .map(|t| {
                        t.raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .sum::<f32>()
                    })
                    .sum();
                std::hint::black_box(s);
            }
        },
    );

    // 2. FP16
    let mut fp16_tensors: Vec<TensorData> = decoded
        .par_iter()
        .map(|t| TensorData {
            name: t.name.clone(),
            dtype: DType::F16,
            shape: t.shape.clone(),
            raw: quantize_fp16_bytes(&t.values),
        })
        .collect();
    let fp16_recon: Vec<DecodedTensor> = fp16_tensors
        .par_iter()
        .map(|t| DecodedTensor {
            name: t.name.clone(),
            shape: t.shape.clone(),
            values: dequantize_fp16_bytes(&t.raw),
        })
        .collect();
    fp16_tensors.extend(passthrough.iter().cloned());
    let fp16_path = run_dir.join("model_fp16.safetensors");
    let fp16_bytes = write_safetensors(&fp16_path, &fp16_tensors, None)?;
    record_variant("fp16", "F16", fp16_path, fp16_bytes, fp16_recon, &|| {
        let s: f32 = fp16_tensors
            .par_iter()
            .filter(|t| t.dtype == DType::F16)
            .map(|t| dequantize_fp16_bytes(&t.raw).into_iter().sum::<f32>())
            .sum();
        std::hint::black_box(s);
    });

    // 3 & 4. INT8 (per-tensor & per-channel)
    for (vname, per_ch) in [("int8_tensor", false), ("int8_channel", true)] {
        let pairs: Vec<(TensorData, TensorData, DecodedTensor)> = decoded
            .par_iter()
            .map(|t| {
                let q = quantize_int8_symmetric(&t.values, &t.shape, per_ch);
                let dq = dequantize_int8(&q, &t.shape);
                let raw_i8: Vec<u8> = q.data.iter().map(|&v| v as u8).collect();
                let td = TensorData {
                    name: t.name.clone(),
                    dtype: DType::I8,
                    shape: t.shape.clone(),
                    raw: raw_i8,
                };
                let sc = TensorData::from_f32(
                    format!("{}.scale", t.name),
                    vec![q.scales.len()],
                    &q.scales,
                );
                let rec = DecodedTensor {
                    name: t.name.clone(),
                    shape: t.shape.clone(),
                    values: dq,
                };
                (td, sc, rec)
            })
            .collect();
        let mut st_tensors = Vec::with_capacity(pairs.len() * 2 + passthrough.len());
        let mut recon = Vec::with_capacity(pairs.len());
        for (td, sc, rec) in pairs {
            st_tensors.push(td);
            st_tensors.push(sc);
            recon.push(rec);
        }
        st_tensors.extend(passthrough.iter().cloned());
        let path = run_dir.join(format!("model_{vname}.safetensors"));
        let bytes = write_safetensors(&path, &st_tensors, None)?;
        let st_ref = &st_tensors;
        let recon_ref = &recon;
        record_variant(vname, "I8", path, bytes, recon.clone(), &|| {
            if has_mlp_eval {
                let _ = mlp_forward(&probe_inputs, recon_ref);
            } else {
                let s: f32 = st_ref
                    .par_iter()
                    .filter(|t| t.dtype == DType::I8)
                    .map(|t| t.raw.iter().map(|&b| (b as i8) as f32).sum::<f32>())
                    .sum();
                std::hint::black_box(s);
            }
        });
    }

    // 5. Packed INT4 (2 weights per byte, block=32)
    let block_size = 32usize;
    let pairs4: Vec<(TensorData, TensorData, DecodedTensor)> = decoded
        .par_iter()
        .map(|t| {
            let q4 = quantize_int4_packed(&t.values, block_size);
            let dq4 = dequantize_int4_packed(&q4, block_size);
            let td = TensorData {
                name: t.name.clone(),
                dtype: DType::U8,
                shape: vec![q4.packed.len()],
                raw: q4.packed,
            };
            let sc = TensorData::from_f32(
                format!("{}.scale", t.name),
                vec![q4.scales.len()],
                &q4.scales,
            );
            let rec = DecodedTensor {
                name: t.name.clone(),
                shape: t.shape.clone(),
                values: dq4,
            };
            (td, sc, rec)
        })
        .collect();
    let mut int4_tensors = Vec::with_capacity(pairs4.len() * 2 + passthrough.len());
    let mut int4_recon = Vec::with_capacity(pairs4.len());
    for (td, sc, rec) in pairs4 {
        int4_tensors.push(td);
        int4_tensors.push(sc);
        int4_recon.push(rec);
    }
    int4_tensors.extend(passthrough.iter().cloned());
    let int4_path = run_dir.join("model_int4_packed.safetensors");
    let int4_bytes = write_safetensors(&int4_path, &int4_tensors, None)?;
    let int4_st_ref = &int4_tensors;
    let int4_ref = &int4_recon;
    record_variant(
        "int4_packed",
        "I4_PACKED",
        int4_path,
        int4_bytes,
        int4_recon.clone(),
        &|| {
            if has_mlp_eval {
                let _ = mlp_forward(&probe_inputs, int4_ref);
            } else {
                let s: f32 = int4_st_ref
                    .par_iter()
                    .filter(|t| t.dtype == DType::U8)
                    .map(|t| {
                        t.raw
                            .iter()
                            .map(|&b| (((b & 0x0F) as i8) - 8) as f32)
                            .sum::<f32>()
                    })
                    .sum();
                std::hint::black_box(s);
            }
        },
    );

    let best = variants
        .iter()
        .filter(|v| (1.0 - v.cosine_sim) <= config.max_cosine_drop)
        .min_by(|a, b| {
            a.size_kb
                .partial_cmp(&b.size_kb)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(&variants[0])
        .clone();

    let best_artifact = variant_artifacts
        .get(&best.variant)
        .cloned()
        .unwrap_or(fp32_path);
    let best_filename = best_artifact
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.safetensors");

    let rs_path = run_dir.join("infer.rs");
    let ts_path = run_dir.join("infer.ts");
    fs::write(
        &rs_path,
        generate_rust_snippet(best_filename, &best.variant),
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        &ts_path,
        generate_ts_web_snippet(best_filename, &[1, in_dim]),
    )
    .map_err(|e| e.to_string())?;

    let ratio = round2(baseline_kb / best.size_kb.max(1e-6));
    let results_path = run_dir.join("results.json");
    let report_path = run_dir.join("report.md");

    let result = CrushResult {
        run_id,
        source_model: source_label,
        backend: "rust-safetensors".to_string(),
        tensor_count: raw_tensors.len(),
        total_params,
        recommended_variant: best.variant.clone(),
        baseline_size_kb: baseline_kb,
        best_size_kb: best.size_kb,
        compression_ratio: ratio,
        variants,
        flips: best_flips,
        output_dir: run_dir.display().to_string(),
        best_artifact_path: best_artifact.display().to_string(),
        rust_snippet_path: rs_path.display().to_string(),
        ts_snippet_path: ts_path.display().to_string(),
        report_path: report_path.display().to_string(),
        results_path: results_path.display().to_string(),
    };

    let json_text = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
    fs::write(&results_path, json_text).map_err(|e| e.to_string())?;

    let mut md = vec![
        format!("# crushml Compression Report ({})", result.run_id),
        String::new(),
        format!(
            "- **Source:** `{}` (`{}`)",
            result.source_model, result.backend
        ),
        format!(
            "- **Tensors:** {} ({} params)",
            result.tensor_count,
            format_params(result.total_params)
        ),
        format!("- **Recommended:** `{}`", result.recommended_variant),
        format!(
            "- **Size:** `{}` -> `{}` (**{:.2}x smaller**)",
            format_bytes_kb(result.baseline_size_kb),
            format_bytes_kb(result.best_size_kb),
            result.compression_ratio
        ),
        String::new(),
        "| Variant | DType | Size | Saved | Cosine Sim | Max Diff | Flips | p50 (ms) |".to_string(),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |".to_string(),
    ];
    for v in &result.variants {
        md.push(format!(
            "| `{}` | `{}` | {} | {:.1}% | {:.6} | {:.5} | {} | {:.4} |",
            v.variant,
            v.dtype,
            format_bytes_kb(v.size_kb),
            v.size_reduction_pct,
            v.cosine_sim,
            v.max_abs_diff,
            v.flipped_samples,
            v.p50_ms
        ));
    }
    fs::write(&report_path, md.join("\n")).map_err(|e| e.to_string())?;

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::{format_bytes_kb, format_params};

    #[test]
    fn test_format_bytes_kb() {
        assert_eq!(format_bytes_kb(0.0), "0.00 KB");
        assert_eq!(format_bytes_kb(512.5), "512.50 KB");
        assert_eq!(format_bytes_kb(1024.0), "1.00 MB");
        assert_eq!(format_bytes_kb(88_738.63), "86.66 MB");
        assert_eq!(format_bytes_kb(1024.0 * 1024.0 * 2.5), "2.50 GB");
    }

    #[test]
    fn test_format_params() {
        assert_eq!(format_params(512), "512");
        assert_eq!(format_params(1_500), "1.50K");
        assert_eq!(format_params(22_713_728), "22.71M");
        assert_eq!(format_params(1_250_000_000), "1.25B");
    }
}
