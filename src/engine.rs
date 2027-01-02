//! Multi-threaded Rust quantization sweep, benchmarking, and artifact bundling engine.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::atomic_file::AtomicFile;
use crate::codegen::{
    generate_onnx_rust_snippet, generate_rust_snippet, generate_ts_bundle_snippet,
    generate_ts_web_snippet,
};
use crate::gguf::{GgufQuantization, GgufWriter};
use crate::onnx::{self, Precision};
use crate::quantize::{
    dequantize_fp16_bytes, dequantize_int4_packed, dequantize_int8, max_abs_diff,
    quantize_fp16_bytes, quantize_int4_packed, quantize_int4_packed_with_clip_search,
    quantize_int8_symmetric, rmse_from_energy, sqnr_from_energies,
};
use crate::safetensors::{
    decode_f32, encode_safetensors_header, CheckpointReader, DType, SafetensorsWriter, TensorData,
    TensorInfo,
};
use crate::sha256::file_sha256_hex;

/// Configuration for a `crushml` quantization sweep.
#[derive(Debug, Clone)]
pub struct CrushConfig {
    pub model_path: Option<PathBuf>,
    pub output_dir: PathBuf,
    pub max_cosine_drop: f64,
    pub int4_clip_search: bool,
    pub skip_1d: bool,
    pub int4_block_size: usize,
    /// Layer name patterns (case-insensitive substrings) kept in FP16 for INT8/INT4 variants.
    pub keep_fp16: Vec<String>,
    pub demo: bool,
    pub seed: u64,
}

impl Default for CrushConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            output_dir: PathBuf::from(".crushml"),
            max_cosine_drop: 0.015,
            int4_clip_search: false,
            skip_1d: false,
            int4_block_size: INT4_BLOCK_SIZE,
            keep_fp16: Vec::new(),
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
    /// Non-finite or undefined SQNR is absent; older reports may omit the metric.
    #[serde(default)]
    pub sqnr_db: Option<f64>,
    /// RMSE is absent if no finite comparison is available.
    #[serde(default)]
    pub rmse: Option<f64>,
    pub max_abs_diff: f64,
    pub flipped_samples: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub artifact: String,
    /// SHA-256 of the written artifact as lowercase hex. Absent for a baseline that is
    /// the input file itself, and in older reports.
    #[serde(default)]
    pub sha256: Option<String>,
}

/// Full output summary for a compression run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrushResult {
    pub run_id: String,
    pub source_model: String,
    pub backend: String,
    /// Worker count of the Rayon pool used for this run; absent in older reports.
    #[serde(default)]
    pub rayon_threads: Option<usize>,
    /// Block size used for packed INT4 quantization; absent in older reports.
    #[serde(default)]
    pub int4_block_size: Option<usize>,
    /// Normalized layer name patterns kept in FP16 for INT8/INT4 variants; absent in older reports.
    #[serde(default)]
    pub keep_fp16_patterns: Vec<String>,
    /// Floating-point tensors kept in FP16 across INT8/INT4 variants; absent in older reports.
    #[serde(default)]
    pub fp16_kept_tensors: Vec<String>,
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

/// Where tensors come from: a checkpoint read on demand, or the generated demo model.
enum TensorSource {
    File(CheckpointReader),
    Memory(Vec<TensorData>),
}

impl TensorSource {
    fn infos(&self) -> Vec<TensorInfo> {
        match self {
            TensorSource::File(reader) => reader.tensors.clone(),
            TensorSource::Memory(tensors) => tensors
                .iter()
                .map(|t| TensorInfo::new(&t.name, t.dtype.clone(), t.shape.clone(), t.raw.len()))
                .collect(),
        }
    }

    fn metadata(&self) -> BTreeMap<String, String> {
        match self {
            TensorSource::File(reader) => reader.metadata.clone(),
            TensorSource::Memory(_) => BTreeMap::new(),
        }
    }

    /// Size of the original weight files; the demo model has none.
    fn size_bytes(&self) -> Result<u64, String> {
        match self {
            TensorSource::File(reader) => reader.size_bytes(),
            TensorSource::Memory(_) => Ok(0),
        }
    }

    fn with_tensor_bytes<R>(
        &mut self,
        index: usize,
        f: impl FnOnce(&TensorInfo, &[u8]) -> Result<R, String>,
    ) -> Result<R, String> {
        match self {
            TensorSource::File(reader) => reader.with_tensor_bytes(index, f),
            TensorSource::Memory(tensors) => {
                let t = tensors
                    .get(index)
                    .ok_or_else(|| format!("Tensor index {index} out of bounds"))?;
                let info = TensorInfo::new(&t.name, t.dtype.clone(), t.shape.clone(), t.raw.len());
                f(&info, &t.raw)
            }
        }
    }
}

pub const INT4_BLOCK_SIZE: usize = 32;

/// Safetensors `__metadata__` key storing original tensor shapes for packed INT4 outputs.
pub const INT4_SHAPES_METADATA_KEY: &str = "crushml_int4_shapes";

/// Safetensors `__metadata__` key storing normalized `--keep-fp16` patterns on mixed-precision outputs.
pub const KEEP_FP16_METADATA_KEY: &str = "crushml_keep_fp16";

/// Parse a comma-separated list of `--keep-fp16` layer name patterns.
///
/// Trims whitespace, lowercases, preserves order, deduplicates, and rejects empty input or empty entries.
pub fn parse_keep_fp16(raw: &str) -> Result<Vec<String>, String> {
    if raw.trim().is_empty() {
        return Err(
            "--keep-fp16 must not be empty; expected comma-separated layer patterns (e.g. norm,head)"
                .into(),
        );
    }

    let mut out = Vec::new();
    for item in raw.split(',') {
        let pattern = item.trim().to_ascii_lowercase();
        if pattern.is_empty() {
            return Err("--keep-fp16 contains an empty pattern".into());
        }
        if !out.contains(&pattern) {
            out.push(pattern);
        }
    }
    Ok(out)
}

/// Normalize `--keep-fp16` patterns supplied via [`CrushConfig::keep_fp16`]:
/// splits comma-separated entries, trims whitespace, lowercases, drops empties,
/// and deduplicates while preserving order.
pub fn normalize_keep_fp16(patterns: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for raw in patterns {
        for item in raw.split(',') {
            let pattern = item.trim().to_ascii_lowercase();
            if !pattern.is_empty() && !out.contains(&pattern) {
                out.push(pattern);
            }
        }
    }
    out
}

/// Whether a tensor name matches any normalized `--keep-fp16` pattern (case-insensitive substring).
pub fn is_kept_fp16(name: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    patterns.iter().any(|p| lower.contains(p.as_str()))
}

/// Validate that a packed INT4 block size is a power of two and at least 8.
pub fn validate_int4_block_size(block_size: usize) -> Result<(), String> {
    if block_size >= 8 && block_size.is_power_of_two() {
        Ok(())
    } else {
        Err(format!(
            "--block-size must be a power of two >= 8 (got {block_size})"
        ))
    }
}
const LATENCY_RUNS: usize = 12;

/// Positions of each variant in the per-variant arrays.
const FP32: usize = 0;
const FP16: usize = 1;
const INT8_TENSOR: usize = 2;
const INT8_CHANNEL: usize = 3;
const INT4: usize = 4;

/// (report name, dtype label, file name) for each variant.
const VARIANTS: [(&str, &str, &str); 5] = [
    ("fp32_baseline", "F32", "model_fp32.safetensors"),
    ("fp16", "F16", "model_fp16.safetensors"),
    ("int8_tensor", "I8", "model_int8_tensor.safetensors"),
    ("int8_channel", "I8", "model_int8_channel.safetensors"),
    ("int4_packed", "I4_PACKED", "model_int4_packed.safetensors"),
];

fn element_size(dtype: &DType) -> usize {
    match dtype {
        DType::F64 => 8,
        DType::F32 => 4,
        DType::F16 | DType::BF16 => 2,
        _ => 1,
    }
}

/// Number of scales `quantize_int8_symmetric` returns for a tensor of this shape.
fn int8_scale_count(shape: &[usize], per_channel: bool) -> usize {
    if per_channel && shape.len() >= 2 && shape[0] > 0 {
        shape[0]
    } else {
        1
    }
}

/// The tensors a variant's file will hold for one floating-point input tensor.
fn declare_outputs(
    variant: usize,
    t: &TensorInfo,
    int4_block_size: usize,
    keep_fp16: bool,
) -> Result<Vec<TensorInfo>, String> {
    let n = t.byte_len / element_size(&t.dtype);
    let data = |dtype: DType, bytes: usize| TensorInfo::new(&t.name, dtype, t.shape.clone(), bytes);
    let bytes_for = |count: usize, width: usize| {
        count
            .checked_mul(width)
            .ok_or_else(|| format!("Output size overflow for tensor '{}'", t.name))
    };
    if keep_fp16 && matches!(variant, INT8_TENSOR | INT8_CHANNEL | INT4) {
        return Ok(vec![data(DType::F16, bytes_for(n, 2)?)]);
    }
    let scale = |count: usize| -> Result<TensorInfo, String> {
        Ok(TensorInfo::new(
            format!("{}.scale", t.name),
            DType::F32,
            vec![count],
            bytes_for(count, 4)?,
        ))
    };
    Ok(match variant {
        FP32 => vec![data(DType::F32, bytes_for(n, 4)?)],
        FP16 => vec![data(DType::F16, bytes_for(n, 2)?)],
        INT8_TENSOR => vec![data(DType::I8, n), scale(1)?],
        INT8_CHANNEL => vec![data(DType::I8, n), scale(int8_scale_count(&t.shape, true))?],
        _ => {
            let packed = n.div_ceil(2);
            vec![
                TensorInfo::new(&t.name, DType::U8, vec![packed], packed),
                scale(n.div_ceil(int4_block_size))?,
            ]
        }
    })
}

/// The tensor list and metadata of a variant's output file.
#[allow(clippy::too_many_arguments)]
fn variant_header(
    variant: usize,
    infos: &[TensorInfo],
    floats: &[usize],
    passthrough: &[usize],
    mut metadata: BTreeMap<String, String>,
    int4_block_size: usize,
    skip_1d: bool,
    keep_fp16_patterns: &[String],
) -> Result<(Vec<TensorInfo>, BTreeMap<String, String>), String> {
    let mut declared = Vec::new();
    for &i in floats {
        if skip_1d && variant >= INT8_TENSOR && infos[i].shape.len() <= 1 {
            declared.push(infos[i].clone());
        } else {
            declared.extend(declare_outputs(
                variant,
                &infos[i],
                int4_block_size,
                is_kept_fp16(&infos[i].name, keep_fp16_patterns),
            )?);
        }
    }
    declared.extend(passthrough.iter().map(|&i| infos[i].clone()));
    metadata.insert(
        "crushml_variant".to_string(),
        VARIANTS[variant].0.to_string(),
    );
    metadata.insert(
        "crushml_version".to_string(),
        env!("CARGO_PKG_VERSION").to_string(),
    );
    if !keep_fp16_patterns.is_empty() && matches!(variant, INT8_TENSOR | INT8_CHANNEL | INT4) {
        metadata.insert(
            KEEP_FP16_METADATA_KEY.to_string(),
            keep_fp16_patterns.join(","),
        );
    }
    if variant == INT4 {
        let shapes: BTreeMap<String, Vec<usize>> = floats
            .iter()
            .filter(|&&i| {
                (!skip_1d || infos[i].shape.len() > 1)
                    && !is_kept_fp16(&infos[i].name, keep_fp16_patterns)
            })
            .map(|&i| (infos[i].name.clone(), infos[i].shape.clone()))
            .collect();
        metadata.insert(
            INT4_SHAPES_METADATA_KEY.to_string(),
            serde_json::to_string(&shapes)
                .map_err(|e| format!("Failed to serialize INT4 tensor shapes metadata: {e}"))?,
        );
    }
    Ok((declared, metadata))
}

/// Exact default-sweep output sizes computed from tensor headers alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SweepVariantFootprint {
    pub variant: String,
    /// Weight and passthrough bytes, excluding generated scale tensors.
    pub payload_bytes: u64,
    /// Bytes occupied by generated F32 scales.
    pub scale_bytes: u64,
    /// 8-byte header length prefix plus the serialized, padded output header.
    pub header_bytes: u64,
    /// Payload + scales + header, for the written variant file.
    pub estimated_size_bytes: u64,
}

/// Header-only footprint of the four files written by a default safetensors sweep.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SweepFootprint {
    pub int4_block_size: usize,
    pub input_payload_bytes: u64,
    pub largest_input_tensor_bytes: u64,
    /// Largest single tensor-data buffer (raw input, decoded/reconstructed F32,
    /// or declared output tensor including scales). Not peak process memory.
    pub largest_streaming_buffer_bytes: u64,
    pub estimated_total_output_bytes: u64,
    pub variants: Vec<SweepVariantFootprint>,
}

/// Estimate a default safetensors sweep without reading or decoding weight payloads.
/// Only the checkpoint headers and shard index are read. Output declarations and
/// padded header encoding are shared with the actual writer. Assumes no `skip_1d`
/// or `keep_fp16` overrides; nonquantized dtypes (including FP8) pass through.
/// The existing input baseline, auxiliary reports and runtime scratch/activations
/// are excluded from the new-file total and per-buffer estimate.
pub fn estimate_sweep_footprint(
    model_path: &Path,
    int4_block_size: usize,
) -> Result<SweepFootprint, String> {
    validate_int4_block_size(int4_block_size)?;
    let reader = CheckpointReader::open(model_path)?;
    let infos = &reader.tensors;
    if infos.is_empty() {
        return Err("Input file contains 0 tensors.".into());
    }
    let (floats, passthrough): (Vec<usize>, Vec<usize>) =
        (0..infos.len()).partition(|&i| infos[i].dtype.is_float());
    if floats.is_empty() {
        return Err("Input file contains no floating-point weight tensors.".into());
    }
    let add = |a: u64, b: u64| {
        a.checked_add(b)
            .ok_or_else(|| "Footprint byte count overflow".to_string())
    };
    let mut input_payload_bytes = 0;
    let mut largest_input_tensor_bytes = 0;
    for t in infos {
        let bytes =
            u64::try_from(t.byte_len).map_err(|_| "Footprint byte count overflow".to_string())?;
        input_payload_bytes = add(input_payload_bytes, bytes)?;
        largest_input_tensor_bytes = largest_input_tensor_bytes.max(bytes);
    }
    let mut largest_streaming_buffer_bytes = largest_input_tensor_bytes;
    for &i in &floats {
        let t = &infos[i];
        let decoded = (t.byte_len / element_size(&t.dtype))
            .checked_mul(4)
            .ok_or_else(|| format!("Decoded tensor size overflow for '{}'", t.name))?;
        largest_streaming_buffer_bytes = largest_streaming_buffer_bytes.max(decoded as u64);
    }
    let mut variants = Vec::with_capacity(4);
    let mut estimated_total_output_bytes = 0;
    for (variant, &(name, _, _)) in VARIANTS.iter().enumerate().skip(FP16) {
        let (declared, metadata) = variant_header(
            variant,
            infos,
            &floats,
            &passthrough,
            reader.metadata.clone(),
            int4_block_size,
            false,
            &[],
        )?;
        // In the default INT8/INT4 declarations each float has its data tensor
        // followed by a scale tensor. Passthrough tensors follow the float pairs.
        // Classify by declaration position, never by a name ending in `.scale`.
        let mut scale_bytes = 0;
        for (i, t) in declared.iter().enumerate() {
            let bytes = u64::try_from(t.byte_len)
                .map_err(|_| "Footprint byte count overflow".to_string())?;
            largest_streaming_buffer_bytes = largest_streaming_buffer_bytes.max(bytes);
            if variant != FP16 && i / 2 < floats.len() && i % 2 == 1 {
                scale_bytes = add(scale_bytes, bytes)?;
            }
        }
        let (header, total_payload) = encode_safetensors_header(&declared, Some(metadata))?;
        let header_bytes = add(8, header.len() as u64)?;
        let estimated_size_bytes = add(header_bytes, total_payload)?;
        estimated_total_output_bytes = add(estimated_total_output_bytes, estimated_size_bytes)?;
        variants.push(SweepVariantFootprint {
            variant: name.to_string(),
            payload_bytes: total_payload - scale_bytes,
            scale_bytes,
            header_bytes,
            estimated_size_bytes,
        });
    }
    Ok(SweepFootprint {
        int4_block_size,
        input_payload_bytes,
        largest_input_tensor_bytes,
        largest_streaming_buffer_bytes,
        estimated_total_output_bytes,
        variants,
    })
}

/// Running totals for one variant, filled tensor by tensor.
#[derive(Default, Clone)]
struct Drift {
    dot: f64,
    norm_base: f64,
    norm_recon: f64,
    error_energy: f64,
    sample_count: usize,
    max_abs_diff: f64,
}

impl Drift {
    // Same additions in the same order as `cosine_similarity` over the
    // concatenated tensors, so the result is bit for bit the same.
    fn add(&mut self, base: &[f32], recon: &[f32]) {
        if base.len() != recon.len() {
            self.error_energy = f64::NAN;
        }
        self.sample_count += base.len();
        for (&x, &y) in base.iter().zip(recon.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            self.dot += xf * yf;
            self.norm_base += xf * xf;
            self.norm_recon += yf * yf;
            let error = xf - yf;
            self.error_energy += error * error;
        }
        self.max_abs_diff = self.max_abs_diff.max(max_abs_diff(base, recon));
    }

    fn cosine(&self) -> f64 {
        self.dot / (self.norm_base.sqrt() * self.norm_recon.sqrt()).max(1e-12)
    }
}

/// Time `work` and add each run's duration to the variant's running totals.
fn add_latency<F: Fn()>(totals: &mut [f64; LATENCY_RUNS], work: F) {
    work();
    for total in totals.iter_mut() {
        let t0 = Instant::now();
        work();
        *total += t0.elapsed().as_secs_f64() * 1000.0;
    }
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

/// A `weight [out, in]` followed by a `bias [out]`, as positions in the tensor list.
struct Layer {
    weight: usize,
    bias: usize,
    out_dim: usize,
    in_dim: usize,
}

fn find_layers(infos: &[TensorInfo], floats: &[usize]) -> Vec<Layer> {
    let mut layers = Vec::new();
    let mut idx = 0;
    while idx + 1 < floats.len() {
        let w = &infos[floats[idx]];
        let b = &infos[floats[idx + 1]];
        if w.shape.len() == 2 && b.shape.len() == 1 && w.shape[0] == b.shape[0] {
            layers.push(Layer {
                weight: floats[idx],
                bias: floats[idx + 1],
                out_dim: w.shape[0],
                in_dim: w.shape[1],
            });
            idx += 2;
        } else {
            idx += 1;
        }
    }
    layers
}

/// Whether an input of width `in_dim` can pass through every layer.
fn layers_connect(layers: &[Layer], in_dim: usize) -> bool {
    let mut width = in_dim;
    for layer in layers {
        if layer.in_dim != width {
            return false;
        }
        width = layer.out_dim;
    }
    !layers.is_empty() && width > 0
}

fn layer_forward(
    inputs: &[Vec<f32>],
    weight: &[f32],
    bias: &[f32],
    layer: &Layer,
    relu: bool,
) -> Vec<Vec<f32>> {
    inputs
        .par_iter()
        .map(|h| {
            let mut next = Vec::with_capacity(layer.out_dim);
            for o in 0..layer.out_dim {
                let row = &weight[o * layer.in_dim..(o + 1) * layer.in_dim];
                let mut sum = bias[o];
                for (&wi, &xi) in row.iter().zip(h.iter()) {
                    sum += wi * xi;
                }
                if relu {
                    sum = sum.max(0.0);
                }
                next.push(sum);
            }
            next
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

fn escape_md_code_cell(s: &str) -> String {
    s.replace('|', "\\|")
}

/// Summarize tensor counts and total bytes per dtype, sorted by descending total
/// bytes, descending count, and ascending dtype name.
fn summarize_dtypes(infos: &[TensorInfo]) -> Vec<(&'static str, usize, u64)> {
    let mut by_dtype: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
    for info in infos {
        let entry = by_dtype.entry(info.dtype.as_str()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(info.byte_len as u64);
    }
    let mut rows: Vec<(&'static str, usize, u64)> = by_dtype
        .into_iter()
        .map(|(dtype, (count, bytes))| (dtype, count, bytes))
        .collect();
    rows.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(b.0))
    });
    rows
}

/// Return up to `limit` largest tensors sorted by descending byte size, with
/// deterministic ascending name tie-breaking.
fn top_largest_tensors(infos: &[TensorInfo], limit: usize) -> Vec<&TensorInfo> {
    let mut ranked: Vec<&TensorInfo> = infos.iter().collect();
    ranked.sort_by(|a, b| {
        b.byte_len
            .cmp(&a.byte_len)
            .then_with(|| a.name.cmp(&b.name))
    });
    ranked.truncate(limit);
    ranked
}

fn append_dtype_breakdown_md(md: &mut Vec<String>, infos: &[TensorInfo]) {
    let rows = summarize_dtypes(infos);
    if rows.is_empty() {
        return;
    }
    md.push(String::new());
    md.push("## DType Breakdown".to_string());
    md.push(String::new());
    md.push("| DType | Tensors | Total Bytes | Size |".to_string());
    md.push("| :--- | ---: | ---: | ---: |".to_string());
    for (dtype, count, total_bytes) in rows {
        md.push(format!(
            "| `{dtype}` | {count} | {total_bytes} | {} |",
            format_bytes_kb(total_bytes as f64 / 1024.0)
        ));
    }
}

fn append_top_tensors_md(md: &mut Vec<String>, infos: &[TensorInfo], limit: usize) {
    let top = top_largest_tensors(infos, limit);
    if top.is_empty() {
        return;
    }
    md.push(String::new());
    md.push(format!("## Top {} Largest Tensors", limit));
    md.push(String::new());
    md.push("| Rank | Tensor | DType | Shape | Bytes | Size |".to_string());
    md.push("| ---: | :--- | :--- | :--- | ---: | ---: |".to_string());
    for (idx, info) in top.iter().enumerate() {
        md.push(format!(
            "| {} | `{}` | `{}` | `{:?}` | {} | {} |",
            idx + 1,
            escape_md_code_cell(&info.name),
            info.dtype.as_str(),
            info.shape,
            info.byte_len,
            format_bytes_kb(info.byte_len as f64 / 1024.0)
        ));
    }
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

fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let s = path.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let abs = if path.is_relative() {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.to_path_buf()
    };

    let mut normalized = PathBuf::new();
    for component in abs.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => match normalized.components().next_back() {
                Some(Component::Normal(_)) => {
                    normalized.pop();
                }
                Some(Component::RootDir) | Some(Component::Prefix(_)) => {}
                _ => normalized.push(component.as_os_str()),
            },
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn normalize_path(path: &Path) -> PathBuf {
    fs::canonicalize(path)
        .map(strip_verbatim_prefix)
        .unwrap_or_else(|_| lexical_normalize(path))
}

/// Absolute path reported as the `fp32_baseline` artifact.
///
/// The Hugging Face cache links an index to a blob with a hashed name. Following that
/// link would lose the `.index.json` name and the shards next to it, so only the
/// directory of an index is resolved.
fn baseline_path(path: &Path) -> PathBuf {
    match (path.parent(), path.file_name()) {
        (Some(dir), Some(name)) if name.to_string_lossy().ends_with(".index.json") => {
            let dir = if dir.as_os_str().is_empty() {
                Path::new(".")
            } else {
                dir
            };
            normalize_path(dir).join(name)
        }
        _ => normalize_path(path),
    }
}

fn create_run_dir(output_dir: &Path) -> Result<(String, PathBuf), String> {
    fs::create_dir_all(output_dir).map_err(|e| format!("Cannot create output dir: {e}"))?;
    let base = make_run_id();
    for suffix in 0u32..10_000 {
        let run_id = if suffix == 0 {
            base.clone()
        } else {
            format!("{base}-{suffix}")
        };
        let candidate = output_dir.join(&run_id);
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok((run_id, candidate)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("Cannot create output dir: {e}")),
        }
    }
    Err(format!(
        "Cannot create unique run directory under {}",
        output_dir.display()
    ))
}

/// Write a new output without overwriting an existing file.
///
/// The file appears only once it is complete, so an error leaves nothing behind.
pub fn write_new_file(path: &Path, contents: impl AsRef<[u8]>) -> Result<(), String> {
    AtomicFile::create_new(path)
        .and_then(|mut file| {
            file.write_all(contents.as_ref())?;
            file.persist()
        })
        .map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

/// Quantize a checkpoint to one precision and write it to a new `.safetensors` file.
///
/// `precision` is `fp16`, `int8_tensor`, `int8_channel` or `int4_packed`. The output is
/// identical to the file that [`run_crush`] writes for that variant, without the sweep.
/// Tensors are loaded one at a time, and non-floating-point tensors are copied unchanged.
///
/// Returns the output size in bytes. Fails if `output` already exists, so the input
/// cannot be overwritten. `output` appears only once it is complete.
pub fn quantize_checkpoint(input: &Path, precision: &str, output: &Path) -> Result<u64, String> {
    let variant = (FP16..VARIANTS.len())
        .find(|&v| VARIANTS[v].0 == precision)
        .ok_or_else(|| format!("Unknown precision '{precision}'"))?;
    let mut reader = CheckpointReader::open(input)?;
    let infos = reader.tensors.clone();
    if infos.is_empty() {
        return Err("Input file contains 0 tensors.".into());
    }
    let (floats, passthrough): (Vec<usize>, Vec<usize>) =
        (0..infos.len()).partition(|&i| infos[i].dtype.is_float());
    if floats.is_empty() {
        return Err("Input file contains no floating-point weight tensors.".into());
    }

    let (declared, metadata) = variant_header(
        variant,
        &infos,
        &floats,
        &passthrough,
        reader.metadata.clone(),
        INT4_BLOCK_SIZE,
        false,
        &[],
    )?;
    let writer = SafetensorsWriter::create_new(output, &declared, Some(metadata))?;
    write_quantized(&mut reader, writer, variant, &floats, &passthrough)
}

fn write_quantized(
    reader: &mut CheckpointReader,
    mut writer: SafetensorsWriter,
    variant: usize,
    floats: &[usize],
    passthrough: &[usize],
) -> Result<u64, String> {
    for &index in floats {
        let (values, shape) = reader.with_tensor_bytes(index, |info, raw| {
            Ok((
                decode_f32(&info.dtype, &info.name, raw)?,
                info.shape.clone(),
            ))
        })?;
        let (data, scales) = match variant {
            FP16 => (quantize_fp16_bytes(&values), None),
            INT8_TENSOR | INT8_CHANNEL => {
                let q = quantize_int8_symmetric(&values, &shape, variant == INT8_CHANNEL);
                (q.data.iter().map(|&v| v as u8).collect(), Some(q.scales))
            }
            _ => {
                let q = quantize_int4_packed(&values, INT4_BLOCK_SIZE);
                (q.packed, Some(q.scales))
            }
        };
        writer.push(&data)?;
        if let Some(scales) = scales {
            writer.push(&TensorData::from_f32("", vec![], &scales).raw)?;
        }
    }
    for &index in passthrough {
        reader.with_tensor_bytes(index, |_info, raw| writer.push(raw))?;
    }
    writer.finish()
}

/// Execute the Rust quantization & benchmarking sweep using the default streaming reader.
pub fn run_crush(config: &CrushConfig) -> Result<CrushResult, String> {
    if let Some(p) = onnx_input(config) {
        return run_crush_onnx(config, p);
    }
    let (source_label, baseline_model_path, source) = if config.demo {
        (
            "demo_mlp_safetensors (64-256-128-8)".to_string(),
            None,
            TensorSource::Memory(generate_demo_tensors(config.seed)),
        )
    } else {
        let p = config
            .model_path
            .as_ref()
            .ok_or_else(|| "Provide a .safetensors path or pass --demo".to_string())?;
        let reader = CheckpointReader::open(p)?;
        (
            normalize_path(p).display().to_string(),
            Some(baseline_path(reader.path())),
            TensorSource::File(reader),
        )
    };
    run_crush_with_source(config, source_label, baseline_model_path, source)
}

/// Execute the Rust quantization & benchmarking sweep using a memory-mapped input reader.
///
/// Returns an error if `config.demo` is `true` because the demo model is generated in memory.
///
/// # Safety
///
/// The caller must ensure that the input file at `config.model_path` is not modified or
/// truncated by any process for the duration of this call (see [`SafetensorsReader::open_mmap`]).
pub unsafe fn run_crush_mmap(config: &CrushConfig) -> Result<CrushResult, String> {
    if config.demo {
        return Err("--mmap cannot be used with --demo".into());
    }
    if onnx_input(config).is_some() {
        return Err("--mmap is not supported for .onnx input".into());
    }
    let p = config
        .model_path
        .as_ref()
        .ok_or_else(|| "Provide a .safetensors path or pass --demo".to_string())?;
    // SAFETY: Caller upholds the `run_crush_mmap` contract that the backing file (or
    // every shard referenced by a sharded index) is not modified or truncated while
    // the reader remains alive inside this function.
    let reader = unsafe { CheckpointReader::open_mmap(p)? };
    run_crush_with_source(
        config,
        normalize_path(p).display().to_string(),
        Some(baseline_path(reader.path())),
        TensorSource::File(reader),
    )
}

fn run_crush_with_source(
    config: &CrushConfig,
    source_label: String,
    baseline_model_path: Option<PathBuf>,
    mut source: TensorSource,
) -> Result<CrushResult, String> {
    let int4_block_size = config.int4_block_size;
    validate_int4_block_size(int4_block_size)?;
    let keep_fp16_patterns = normalize_keep_fp16(&config.keep_fp16);
    let (run_id, run_dir) = create_run_dir(&config.output_dir)?;
    let run_dir = normalize_path(&run_dir);

    let infos = source.infos();
    if infos.is_empty() {
        return Err("Input file contains 0 tensors.".into());
    }
    let (floats, passthrough): (Vec<usize>, Vec<usize>) =
        (0..infos.len()).partition(|&i| infos[i].dtype.is_float());
    if floats.is_empty() {
        return Err("Input file contains no floating-point weight tensors.".into());
    }

    let total_params: usize = floats
        .iter()
        .map(|&i| infos[i].byte_len / element_size(&infos[i].dtype))
        .sum::<usize>()
        + passthrough
            .iter()
            .map(|&i| infos[i].shape.iter().product::<usize>())
            .sum::<usize>();

    // Each output's header is written first, so its tensors are declared here.
    // When `!config.demo`, reuse the original input (file or shard index) as the `fp32_baseline`
    // artifact instead of writing a duplicate `model_fp32.safetensors`.
    let paths: Vec<PathBuf> = VARIANTS
        .iter()
        .enumerate()
        .map(|(variant, v)| {
            if variant == FP32 {
                baseline_model_path
                    .clone()
                    .unwrap_or_else(|| run_dir.join(v.2))
            } else {
                run_dir.join(v.2)
            }
        })
        .collect();
    let base_metadata = source.metadata();
    let mut writers: Vec<Option<SafetensorsWriter>> = Vec::with_capacity(VARIANTS.len());
    for (variant, path) in paths.iter().enumerate() {
        if variant == FP32 && baseline_model_path.is_some() {
            writers.push(None);
            continue;
        }
        let (declared, metadata) = variant_header(
            variant,
            &infos,
            &floats,
            &passthrough,
            base_metadata.clone(),
            int4_block_size,
            config.skip_1d,
            &keep_fp16_patterns,
        )?;
        writers.push(Some(SafetensorsWriter::create_new(
            path,
            &declared,
            Some(metadata),
        )?));
    }

    // Optional demo forward-pass probe if tensors form an MLP
    let first = &infos[floats[0]];
    let in_dim = if first.shape.len() == 2 {
        first.shape[1]
    } else {
        64
    };
    let mut rng = config.seed ^ 0xA5A5_5A5A_1234_5678;
    let probe_inputs: Vec<Vec<f32>> = (0..128)
        .map(|_| (0..in_dim).map(|_| lcg_next(&mut rng)).collect())
        .collect();
    let layers = find_layers(&infos, &floats);
    let has_mlp_eval = layers_connect(&layers, in_dim);

    let mut drift = vec![Drift::default(); VARIANTS.len()];
    let mut latency = vec![[0.0_f64; LATENCY_RUNS]; VARIANTS.len()];
    let mut activations: Vec<Vec<Vec<f32>>> = vec![probe_inputs; VARIANTS.len()];
    let mut next_layer = 0;
    // The current layer's weights, one per variant, until its bias arrives.
    let mut pending_weights: Vec<Vec<f32>> = Vec::new();
    let mut fp16_kept_tensors: Vec<String> = Vec::new();

    // One tensor at a time: load it, quantize it, write it, then drop it.
    for &index in &floats {
        let (values, shape, name, original_raw) =
            source.with_tensor_bytes(index, |info, raw| {
                Ok((
                    decode_f32(&info.dtype, &info.name, raw)?,
                    info.shape.clone(),
                    info.name.clone(),
                    if config.skip_1d && info.shape.len() <= 1 {
                        Some(raw.to_vec())
                    } else {
                        None
                    },
                ))
            })?;
        let shape = &shape;
        let name = &name;

        // FP32 (only written to disk in demo mode)
        if let Some(writer) = writers[FP32].as_mut() {
            let fp32 = TensorData::from_f32(name, shape.clone(), &values);
            writer.push(&fp32.raw)?;
        }

        // FP16
        let fp16 = quantize_fp16_bytes(&values);
        if let Some(writer) = writers[FP16].as_mut() {
            writer.push(&fp16)?;
        }

        let skip_1d = config.skip_1d && shape.len() <= 1;
        let kept_fp16 = !skip_1d && is_kept_fp16(name, &keep_fp16_patterns);
        let fp16_recon = dequantize_fp16_bytes(&fp16);

        let (recon, latency_raws) = if skip_1d {
            for variant in [INT8_TENSOR, INT8_CHANNEL, INT4] {
                if let Some(writer) = writers[variant].as_mut() {
                    writer.push(
                        original_raw
                            .as_deref()
                            .expect("1D tensor bytes must be preserved when skipping"),
                    )?;
                }
            }
            (
                [
                    values.clone(),
                    fp16_recon,
                    values.clone(),
                    values.clone(),
                    values.clone(),
                ],
                None,
            )
        } else if kept_fp16 {
            fp16_kept_tensors.push(name.clone());
            for variant in [INT8_TENSOR, INT8_CHANNEL, INT4] {
                if let Some(writer) = writers[variant].as_mut() {
                    writer.push(&fp16)?;
                }
            }
            (
                [
                    values.clone(),
                    fp16_recon.clone(),
                    fp16_recon.clone(),
                    fp16_recon.clone(),
                    fp16_recon,
                ],
                None,
            )
        } else {
            // INT8 (per-tensor & per-channel)
            let mut int8 = Vec::with_capacity(2);
            for (variant, per_channel) in [(INT8_TENSOR, false), (INT8_CHANNEL, true)] {
                let q = quantize_int8_symmetric(&values, shape, per_channel);
                let raw: Vec<u8> = q.data.iter().map(|&v| v as u8).collect();
                if let Some(writer) = writers[variant].as_mut() {
                    writer.push(&raw)?;
                    writer.push(&TensorData::from_f32("", vec![], &q.scales).raw)?;
                }
                int8.push((dequantize_int8(&q, shape), raw));
            }

            // Packed INT4
            let q4 = quantize_int4_packed_with_clip_search(
                &values,
                int4_block_size,
                config.int4_clip_search,
            );
            if let Some(writer) = writers[INT4].as_mut() {
                writer.push(&q4.packed)?;
                writer.push(&TensorData::from_f32("", vec![], &q4.scales).raw)?;
            }

            let (int8_channel, int8_channel_raw) = int8.pop().expect("two INT8 variants");
            let (int8_tensor, int8_tensor_raw) = int8.pop().expect("two INT8 variants");
            (
                [
                    values.clone(),
                    fp16_recon,
                    int8_tensor,
                    int8_channel,
                    dequantize_int4_packed(&q4, int4_block_size),
                ],
                Some((int8_tensor_raw, int8_channel_raw, q4.packed)),
            )
        };
        for (d, r) in drift.iter_mut().zip(recon.iter()) {
            d.add(&values, r);
        }

        // Without a runnable MLP, latency is the time to read the weights back.
        add_latency(&mut latency[FP16], || {
            std::hint::black_box(dequantize_fp16_bytes(&fp16).into_iter().sum::<f32>());
        });
        if !has_mlp_eval {
            add_latency(&mut latency[FP32], || {
                std::hint::black_box(values.iter().copied().sum::<f32>());
            });
            if let Some((int8_tensor_raw, int8_channel_raw, int4_packed)) = latency_raws {
                for (variant, raw) in [
                    (INT8_TENSOR, &int8_tensor_raw),
                    (INT8_CHANNEL, &int8_channel_raw),
                ] {
                    add_latency(&mut latency[variant], || {
                        std::hint::black_box(raw.iter().map(|&b| (b as i8) as f32).sum::<f32>());
                    });
                }
                add_latency(&mut latency[INT4], || {
                    let s: f32 = int4_packed
                        .iter()
                        .map(|&b| (((b & 0x0F) as i8) - 8) as f32)
                        .sum();
                    std::hint::black_box(s);
                });
            } else {
                for variant in [INT8_TENSOR, INT8_CHANNEL, INT4] {
                    add_latency(&mut latency[variant], || {
                        std::hint::black_box(dequantize_fp16_bytes(&fp16).into_iter().sum::<f32>());
                    });
                }
            }
            continue;
        }

        let Some(layer) = layers.get(next_layer) else {
            continue;
        };
        if index == layer.weight {
            pending_weights = recon.into();
        } else if index == layer.bias {
            let relu = next_layer + 1 < layers.len();
            for (variant, (w, b)) in pending_weights.iter().zip(recon.iter()).enumerate() {
                let inputs = &activations[variant];
                if variant != FP16 {
                    add_latency(&mut latency[variant], || {
                        std::hint::black_box(layer_forward(inputs, w, b, layer, relu));
                    });
                }
                activations[variant] = layer_forward(inputs, w, b, layer, relu);
            }
            pending_weights.clear();
            next_layer += 1;
        }
    }

    // Non-float tensors are copied unchanged into every output.
    for &index in &passthrough {
        source.with_tensor_bytes(index, |_info, raw| {
            for writer in writers.iter_mut().flatten() {
                writer.push(raw)?;
            }
            Ok(())
        })?;
    }
    // Read baseline size and release the input handle (and any memory mapping)
    // before finalizing outputs or writing snippet/report/results files.
    let baseline_size_bytes = source.size_bytes()?;
    drop(source);
    let written: Vec<bool> = writers.iter().map(Option::is_some).collect();
    let sizes = writers
        .into_iter()
        .map(|writer| match writer {
            Some(w) => w.finish(),
            None => Ok(baseline_size_bytes),
        })
        .collect::<Result<Vec<u64>, String>>()?;
    let digests = paths
        .par_iter()
        .zip(&written)
        .map(|(path, &written)| written.then(|| file_sha256_hex(path)).transpose())
        .collect::<Result<Vec<Option<String>>, String>>()?;

    let fp32_bytes = sizes[FP32];
    let baseline_kb = round2(fp32_bytes as f64 / 1024.0);

    let base_preds: Vec<usize> = activations[FP32].iter().map(|l| argmax(l)).collect();
    let mut variants = Vec::new();
    let mut best_flips: Vec<FlipRecord> = Vec::new();

    for (variant, &(name, dtype_label, _)) in VARIANTS.iter().enumerate() {
        let kb = round2(sizes[variant] as f64 / 1024.0);
        let saved = round2((1.0 - (kb / baseline_kb.max(1e-6))) * 100.0);
        let cos = round6(drift[variant].cosine());
        let mad = round6(drift[variant].max_abs_diff);

        let mut times = latency[variant];
        times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = round4(times[LATENCY_RUNS / 2]);
        let p95_idx = ((LATENCY_RUNS as f64) * 0.95).floor() as usize;
        let p95 = round4(times[p95_idx.min(LATENCY_RUNS - 1)]);

        let (acc, acc_delta, flips_cnt, flips) = if has_mlp_eval {
            let preds: Vec<usize> = activations[variant].iter().map(|l| argmax(l)).collect();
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
        let artifact_path = &paths[variant];
        variants.push(VariantReport {
            variant: name.to_string(),
            dtype: dtype_label.to_string(),
            size_kb: kb,
            size_reduction_pct: saved,
            accuracy: acc,
            accuracy_delta: acc_delta,
            cosine_sim: cos,
            sqnr_db: sqnr_from_energies(drift[variant].norm_base, drift[variant].error_energy),
            rmse: rmse_from_energy(drift[variant].error_energy, drift[variant].sample_count),
            max_abs_diff: mad,
            flipped_samples: flips_cnt,
            p50_ms: p50,
            p95_ms: p95,
            artifact: artifact_path.display().to_string(),
            sha256: digests[variant].clone(),
        });
    }

    write_run_outputs(
        config,
        RunSummary {
            run_id,
            run_dir,
            source_label,
            backend: "rust-safetensors",
            int4_block_size: Some(int4_block_size),
            keep_fp16_patterns,
            fp16_kept_tensors,
            total_params,
            infos,
            variants,
            flips: best_flips,
            notes: Vec::new(),
        },
        |filename, variant| {
            (
                generate_rust_snippet(filename, variant),
                generate_ts_web_snippet(filename, &[1, in_dim]),
            )
        },
    )
}

/// What a sweep measured, ready to be written out.
struct RunSummary {
    run_id: String,
    run_dir: PathBuf,
    source_label: String,
    backend: &'static str,
    int4_block_size: Option<usize>,
    keep_fp16_patterns: Vec<String>,
    fp16_kept_tensors: Vec<String>,
    total_params: usize,
    infos: Vec<TensorInfo>,
    /// The baseline comes first.
    variants: Vec<VariantReport>,
    flips: Vec<FlipRecord>,
    /// Extra lines for `report.md`.
    notes: Vec<String>,
}

/// Pick the recommended variant, then write the snippets, `results.json` and `report.md`.
/// `snippets` returns the Rust and TypeScript source for an artifact file name and variant.
fn write_run_outputs(
    config: &CrushConfig,
    summary: RunSummary,
    snippets: impl FnOnce(&str, &str) -> (String, String),
) -> Result<CrushResult, String> {
    let RunSummary {
        run_id,
        run_dir,
        source_label,
        backend,
        int4_block_size,
        keep_fp16_patterns,
        fp16_kept_tensors,
        total_params,
        infos,
        variants,
        flips,
        notes,
    } = summary;
    let baseline_kb = variants[0].size_kb;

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

    let best_artifact = PathBuf::from(&best.artifact);
    let best_filename = best_artifact
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.safetensors");

    let rs_path = run_dir.join("infer.rs");
    let ts_path = run_dir.join("infer.ts");
    let (rs_source, ts_source) = snippets(best_filename, &best.variant);
    write_new_file(&rs_path, rs_source)?;
    write_new_file(&ts_path, ts_source)?;

    let ratio = round2(baseline_kb / best.size_kb.max(1e-6));
    let results_path = run_dir.join("results.json");
    let report_path = run_dir.join("report.md");

    let result = CrushResult {
        run_id,
        source_model: source_label,
        backend: backend.to_string(),
        rayon_threads: Some(rayon::current_num_threads()),
        int4_block_size,
        keep_fp16_patterns,
        fp16_kept_tensors,
        tensor_count: infos.len(),
        total_params,
        recommended_variant: best.variant.clone(),
        baseline_size_kb: baseline_kb,
        best_size_kb: best.size_kb,
        compression_ratio: ratio,
        variants,
        flips,
        output_dir: run_dir.display().to_string(),
        best_artifact_path: best_artifact.display().to_string(),
        rust_snippet_path: rs_path.display().to_string(),
        ts_snippet_path: ts_path.display().to_string(),
        report_path: report_path.display().to_string(),
        results_path: results_path.display().to_string(),
    };

    let json_text = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
    write_new_file(&results_path, json_text)?;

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
    ];
    if !result.keep_fp16_patterns.is_empty() {
        let noun = if result.fp16_kept_tensors.len() == 1 {
            "tensor"
        } else {
            "tensors"
        };
        md.push(format!(
            "- **Keep FP16:** `{}` ({} {noun} kept in `F16` for INT8/INT4)",
            escape_md_code_cell(&result.keep_fp16_patterns.join(", ")),
            result.fp16_kept_tensors.len()
        ));
    }
    md.extend([
        String::new(),
        "| Variant | DType | Size | Saved | Cosine Sim | SQNR (dB) | RMSE | Max Diff | Flips | p50 (ms) |".to_string(),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |".to_string(),
    ]);
    for v in &result.variants {
        let sqnr = v
            .sqnr_db
            .map_or_else(|| "N/A".into(), |v| format!("{v:.2}"));
        let rmse = v.rmse.map_or_else(|| "N/A".into(), |v| format!("{v:.6e}"));
        md.push(format!(
            "| `{}` | `{}` | {} | {:.1}% | {:.6} | {} | {} | {:.5} | {} | {:.4} |",
            v.variant,
            v.dtype,
            format_bytes_kb(v.size_kb),
            v.size_reduction_pct,
            v.cosine_sim,
            sqnr,
            rmse,
            v.max_abs_diff,
            v.flipped_samples,
            v.p50_ms
        ));
    }
    md.push(String::new());
    md.push("SQNR is N/A when the signal or error energy is zero, or when the comparison is unavailable. RMSE is zero for exact finite reconstruction.".to_string());
    if !notes.is_empty() {
        md.push(String::new());
        md.extend(notes);
    }
    append_dtype_breakdown_md(&mut md, &infos);
    append_top_tensors_md(&mut md, &infos, 5);
    write_new_file(&report_path, md.join("\n"))?;

    Ok(result)
}

/// Whether a path names an ONNX model.
pub fn is_onnx_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
}

fn onnx_input(config: &CrushConfig) -> Option<&Path> {
    config
        .model_path
        .as_deref()
        .filter(|p| !config.demo && is_onnx_path(p))
}

/// The sweep for `.onnx` input: FP16 and INT8 QDQ models, measured on the weights
/// decoded back from each written model.
fn run_crush_onnx(config: &CrushConfig, path: &Path) -> Result<CrushResult, String> {
    if config.int4_clip_search || config.int4_block_size != INT4_BLOCK_SIZE {
        return Err("INT4 options are not supported for .onnx input".into());
    }
    let keep_fp16_patterns = normalize_keep_fp16(&config.keep_fp16);
    let model = onnx::read_model_file(path)?;
    let (initializers, fp16_kept_tensors) =
        onnx::initializers_with_keep(&model, &keep_fp16_patterns)?;

    // Drift is measured over the weights a variant may rewrite. Everything else is
    // copied unchanged and would only dilute the numbers.
    let weights: Vec<(&str, &[f32])> = initializers
        .iter()
        .filter(|t| t.quantizable)
        .filter_map(|t| Some((t.name.as_str(), t.values.as_deref()?)))
        .collect();
    if weights.is_empty() {
        return Err("The model has no quantizable weights.".into());
    }

    let (run_id, run_dir) = create_run_dir(&config.output_dir)?;
    let run_dir = normalize_path(&run_dir);
    let mut variants = Vec::new();
    let mut notes = Vec::new();
    let mut baseline_kb = 0.0;

    let half_only = initializers
        .iter()
        .filter(|t| t.quantizable)
        .all(|t| t.data_type == onnx::FLOAT16);
    for (name, dtype_label, precision) in [
        ("fp32_baseline", if half_only { "F16" } else { "F32" }, None),
        ("fp16", "F16", Some(Precision::Fp16)),
        ("int8_tensor", "I8", Some(Precision::Int8Tensor)),
        ("int8_channel", "I8", Some(Precision::Int8Channel)),
    ] {
        let (artifact, bytes) = match precision {
            None => (baseline_path(path), None),
            Some(precision) => {
                match onnx::quantize_with_keep(&model, precision, &keep_fp16_patterns) {
                    Ok(bytes) => {
                        let artifact = run_dir.join(format!("model_{name}.onnx"));
                        write_new_file(&artifact, &bytes)?;
                        (artifact, Some(bytes))
                    }
                    Err(e) => {
                        eprintln!("Warning: skipping {name}: {e}");
                        notes.push(format!("Skipped `{name}`: {e}"));
                        continue;
                    }
                }
            }
        };
        let bytes = bytes.as_deref().unwrap_or(&model);

        let decoded = onnx::read_weights(bytes)?;
        let mut drift = Drift::default();
        for &(weight, base) in &weights {
            let recon = decoded
                .get(weight)
                .filter(|recon| recon.len() == base.len())
                .ok_or_else(|| format!("{name} output lost weight '{weight}'"))?;
            drift.add(base, recon);
        }
        // Without a runtime, latency is the time to decode the weights.
        let mut times = [0.0_f64; LATENCY_RUNS];
        add_latency(&mut times, || {
            std::hint::black_box(onnx::read_weights(bytes).ok());
        });
        times.sort_by(f64::total_cmp);

        let kb = round2(bytes.len() as f64 / 1024.0);
        if precision.is_none() {
            baseline_kb = kb;
        }
        variants.push(VariantReport {
            variant: name.to_string(),
            dtype: dtype_label.to_string(),
            size_kb: kb,
            size_reduction_pct: round2((1.0 - (kb / baseline_kb.max(1e-6))) * 100.0),
            accuracy: None,
            accuracy_delta: None,
            cosine_sim: round6(drift.cosine()),
            sqnr_db: sqnr_from_energies(drift.norm_base, drift.error_energy),
            rmse: rmse_from_energy(drift.error_energy, drift.sample_count),
            max_abs_diff: round6(drift.max_abs_diff),
            flipped_samples: 0,
            p50_ms: round4(times[LATENCY_RUNS / 2]),
            p95_ms: round4(times[LATENCY_RUNS - 1]),
            artifact: artifact.display().to_string(),
            sha256: precision.map(|_| file_sha256_hex(&artifact)).transpose()?,
        });
    }

    let infos: Vec<TensorInfo> = initializers
        .iter()
        .filter_map(|t| {
            let (dtype, width) = match t.data_type {
                onnx::FLOAT => (DType::F32, 4),
                onnx::FLOAT16 => (DType::F16, 2),
                onnx::INT8 => (DType::I8, 1),
                2 => (DType::U8, 1),
                6 => (DType::I32, 4),
                7 => (DType::I64, 8),
                9 => (DType::BOOL, 1),
                11 => (DType::F64, 8),
                _ => return None,
            };
            let count: usize = t.dims.iter().product();
            Some(TensorInfo::new(
                &t.name,
                dtype,
                t.dims.clone(),
                count.saturating_mul(width),
            ))
        })
        .collect();
    let total_params = infos.iter().fold(0usize, |total, t| {
        total.saturating_add(t.shape.iter().product())
    });
    notes.push(
        "Metrics cover the rank-2+ float weights. Accuracy is not measured for `.onnx` input."
            .to_string(),
    );

    write_run_outputs(
        config,
        RunSummary {
            run_id,
            run_dir,
            source_label: normalize_path(path).display().to_string(),
            backend: "rust-onnx",
            int4_block_size: None,
            keep_fp16_patterns,
            fp16_kept_tensors,
            total_params,
            infos,
            variants,
            flips: Vec::new(),
            notes,
        },
        |filename, variant| {
            (
                generate_onnx_rust_snippet(filename, variant),
                generate_ts_bundle_snippet(filename),
            )
        },
    )
}

/// Exported GGUF artifact information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufArtifact {
    pub quantization: String,
    pub path: String,
    pub size_bytes: u64,
    #[serde(default)]
    pub cosine_similarity: f64,
    #[serde(default)]
    pub max_abs_diff: f64,
}

/// One GGUF file being written, with the drift of the tensors stored so far.
struct GgufOutput {
    label: &'static str,
    path: PathBuf,
    writer: GgufWriter,
    drift: Drift,
}

impl GgufOutput {
    fn finish(self) -> Result<GgufArtifact, String> {
        let size_bytes = self.writer.finish()?;
        let (cosine_similarity, max_abs_diff) = if self.drift.sample_count == 0 {
            (1.0, 0.0)
        } else {
            (round6(self.drift.cosine()), round6(self.drift.max_abs_diff))
        };
        Ok(GgufArtifact {
            quantization: self.label.to_string(),
            path: self.path.display().to_string(),
            size_bytes,
            cosine_similarity,
            max_abs_diff,
        })
    }
}

/// Summary of a GGUF export operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufExportResult {
    pub source_model: String,
    pub tensor_count: usize,
    pub output_dir: String,
    pub artifacts: Vec<GgufArtifact>,
}

const DEFAULT_GGUF_QUANTIZATIONS: [GgufQuantization; 2] =
    [GgufQuantization::Q4_0, GgufQuantization::Q8_0];

fn gguf_quantization_spec(quantization: GgufQuantization) -> (&'static str, &'static str) {
    match quantization {
        GgufQuantization::Q4_0 => ("model_q4_0.gguf", "Q4_0"),
        GgufQuantization::Q4_1 => ("model_q4_1.gguf", "Q4_1"),
        GgufQuantization::Q5_0 => ("model_q5_0.gguf", "Q5_0"),
        GgufQuantization::Q8_0 => ("model_q8_0.gguf", "Q8_0"),
        GgufQuantization::Q8_1 => ("model_q8_1.gguf", "Q8_1"),
    }
}

fn validate_gguf_quantizations(quantizations: &[GgufQuantization]) -> Result<(), String> {
    if quantizations.is_empty() {
        return Err("At least one GGUF quantization type must be selected".into());
    }
    for (idx, &quantization) in quantizations.iter().enumerate() {
        if quantizations[..idx].contains(&quantization) {
            let (_, label) = gguf_quantization_spec(quantization);
            return Err(format!(
                "Duplicate GGUF type '{}'",
                label.to_ascii_lowercase()
            ));
        }
    }
    Ok(())
}

/// Parse a comma-separated list of GGUF quantization types (`q4_0`, `q4_1`, `q5_0`, `q8_0`,
/// `q8_1`).
///
/// Preserves the caller's explicit order and rejects empty input, empty entries, unknown
/// type names, and duplicates.
pub fn parse_gguf_types(raw: &str) -> Result<Vec<GgufQuantization>, String> {
    if raw.trim().is_empty() {
        return Err("--gguf-types must not be empty; expected q4_0, q4_1, q5_0, q8_0, q8_1".into());
    }

    let mut selected = Vec::new();
    for item in raw.split(',') {
        let token = item.trim();
        if token.is_empty() {
            return Err("--gguf-types contains an empty entry".into());
        }
        let quantization = match token {
            "q4_0" => GgufQuantization::Q4_0,
            "q4_1" => GgufQuantization::Q4_1,
            "q5_0" => GgufQuantization::Q5_0,
            "q8_0" => GgufQuantization::Q8_0,
            "q8_1" => GgufQuantization::Q8_1,
            other => {
                return Err(format!(
                    "Invalid GGUF type '{other}'; expected one of: q4_0, q4_1, q5_0, q8_0, q8_1"
                ));
            }
        };
        selected.push(quantization);
    }

    validate_gguf_quantizations(&selected)?;
    Ok(selected)
}

/// Export Q4_0 and Q8_0 GGUF tensor containers.
pub fn run_gguf_export(config: &CrushConfig) -> Result<GgufExportResult, String> {
    run_gguf_export_with_types(config, &DEFAULT_GGUF_QUANTIZATIONS)
}

/// Export GGUF tensor containers for an explicit subset and order of quantization types.
///
/// Rejects empty or duplicate selections before reading inputs or creating output files,
/// and computes per-artifact `cosine_similarity` and `max_abs_diff`. Tensors are read,
/// converted and written one at a time, so the largest tensor sets the peak memory use
/// rather than the size of the checkpoint. `Q8_1` is an
/// intermediate GGML dot-product format (not a standard stored model weight format), and
/// exported files are tensor containers rather than inference-ready models.
pub fn run_gguf_export_with_types(
    config: &CrushConfig,
    quantizations: &[GgufQuantization],
) -> Result<GgufExportResult, String> {
    validate_gguf_quantizations(quantizations)?;
    if onnx_input(config).is_some() {
        return Err("GGUF export is not supported for .onnx input".into());
    }

    let (source_model, mut source) = if config.demo {
        (
            "demo_mlp_safetensors (64-256-128-8)".to_string(),
            TensorSource::Memory(generate_demo_tensors(config.seed)),
        )
    } else {
        let path = config
            .model_path
            .as_ref()
            .ok_or_else(|| "Provide a .safetensors path or pass --demo".to_string())?;

        (
            path.display().to_string(),
            TensorSource::File(CheckpointReader::open(path)?),
        )
    };

    let infos = source.infos();
    if infos.is_empty() {
        return Err("Input file contains 0 tensors".into());
    }

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();

    let run_dir = config.output_dir.join(format!("run-{timestamp}-gguf"));

    fs::create_dir_all(&config.output_dir).map_err(|error| error.to_string())?;

    fs::create_dir(&run_dir).map_err(|error| error.to_string())?;

    let export = (|| {
        let mut outputs = quantizations
            .iter()
            .map(|&quantization| {
                let (filename, label) = gguf_quantization_spec(quantization);
                let path = run_dir.join(filename);
                Ok(GgufOutput {
                    label,
                    writer: GgufWriter::create(&path, &infos, quantization)?,
                    path,
                    drift: Drift::default(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;

        // Only one source tensor is in memory at a time, however many files are written.
        for index in 0..infos.len() {
            source.with_tensor_bytes(index, |info, raw| {
                let base = if info.dtype.is_float() {
                    Some(decode_f32(&info.dtype, &info.name, raw)?)
                } else {
                    None
                };
                for output in &mut outputs {
                    let stored = output.writer.push(raw)?;
                    if let Some(base) = &base {
                        output.drift.add(base, &stored.to_f32()?);
                    }
                }
                Ok(())
            })?;
        }

        let artifacts = outputs
            .into_iter()
            .map(GgufOutput::finish)
            .collect::<Result<Vec<_>, _>>()?;

        Ok(GgufExportResult {
            source_model,
            tensor_count: infos.len(),
            output_dir: run_dir.display().to_string(),
            artifacts,
        })
    })();

    if export.is_err() {
        let _ = fs::remove_dir_all(&run_dir);
    }

    export
}

/// Precision levels selectable by [`allocate_mixed_precision_budget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AllocPrecision {
    Int4,
    Int8,
    Fp16,
}

impl AllocPrecision {
    /// Lowercase precision identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            AllocPrecision::Int4 => "int4",
            AllocPrecision::Int8 => "int8",
            AllocPrecision::Fp16 => "fp16",
        }
    }

    const ALL: [AllocPrecision; 3] = [
        AllocPrecision::Int4,
        AllocPrecision::Int8,
        AllocPrecision::Fp16,
    ];
}

/// Per-tensor size and reconstruction error profile for [`allocate_mixed_precision_budget`].
///
/// Arrays are ordered `[INT4, INT8, FP16]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorBudgetProfile {
    pub name: String,
    pub bytes_by_precision: [u64; 3],
    pub error_by_precision: [f64; 3],
}

/// One tensor's assigned precision in a [`MixedPrecisionPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorAllocation {
    pub name: String,
    pub precision: AllocPrecision,
    pub bytes: u64,
    pub error: f64,
}

/// Output plan returned by [`allocate_mixed_precision_budget`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixedPrecisionPlan {
    pub target_bytes: u64,
    pub total_bytes: u64,
    pub total_error: f64,
    /// `true` when every tensor is assigned `FP16` (including empty input or surplus budget).
    pub saturated: bool,
    pub allocations: Vec<TensorAllocation>,
}

/// Assign each tensor `INT4`, `INT8`, or `FP16` under a byte budget using greedy
/// marginal-error-per-byte upgrades starting from all-`INT4`.
///
/// - Rejects empty tensor names, non-finite/negative errors, decreasing byte sizes
///   across `[INT4, INT8, FP16]`, arithmetic overflow, and infeasible budgets smaller
///   than the all-`INT4` floor.
/// - Saturates at all-`FP16` (`saturated = true`) when `target_bytes` meets or exceeds
///   the all-`FP16` total size.
/// - Evaluates both one-step (`INT4 -> INT8`, `INT8 -> FP16`) and direct (`INT4 -> FP16`)
///   upgrades with deterministic tie-breaking (efficiency desc, error drop desc, byte
///   cost asc, name asc, target precision asc).
pub fn allocate_mixed_precision_budget(
    profiles: &[TensorBudgetProfile],
    target_bytes: u64,
) -> Result<MixedPrecisionPlan, String> {
    if profiles.is_empty() {
        return Ok(MixedPrecisionPlan {
            target_bytes,
            total_bytes: 0,
            total_error: 0.0,
            saturated: true,
            allocations: Vec::new(),
        });
    }

    let mut min_bytes = 0u64;
    let mut max_bytes = 0u64;
    for profile in profiles {
        if profile.name.trim().is_empty() {
            return Err("Tensor name must not be empty".into());
        }
        let [b4, b8, b16] = profile.bytes_by_precision;
        if b4 > b8 || b8 > b16 {
            return Err(format!(
                "Tensor '{}' must have non-decreasing byte sizes [INT4, INT8, FP16], got [{b4}, {b8}, {b16}]",
                profile.name
            ));
        }
        for (prec, &err) in AllocPrecision::ALL
            .iter()
            .zip(profile.error_by_precision.iter())
        {
            if !err.is_finite() || err < 0.0 {
                return Err(format!(
                    "Tensor '{}' has invalid {} error {err} (must be finite and >= 0)",
                    profile.name,
                    prec.as_str()
                ));
            }
        }
        min_bytes = min_bytes
            .checked_add(b4)
            .ok_or_else(|| "Total all-INT4 byte size overflows u64".to_string())?;
        max_bytes = max_bytes
            .checked_add(b16)
            .ok_or_else(|| "Total all-FP16 byte size overflows u64".to_string())?;
    }

    if target_bytes < min_bytes {
        return Err(format!(
            "Target budget {target_bytes} bytes is below minimum all-INT4 size of {min_bytes} bytes"
        ));
    }

    let mut levels = if target_bytes >= max_bytes {
        vec![2usize; profiles.len()]
    } else {
        vec![0usize; profiles.len()]
    };
    let mut total_bytes = if target_bytes >= max_bytes {
        max_bytes
    } else {
        min_bytes
    };

    if target_bytes < max_bytes {
        loop {
            let remaining = target_bytes - total_bytes;
            let mut best: Option<(usize, usize, u64, f64, f64)> = None;
            // Tuple: (tensor_idx, next_level, delta_bytes, delta_error, gain_per_byte)
            for (idx, profile) in profiles.iter().enumerate() {
                let cur = levels[idx];
                if cur == 2 {
                    continue;
                }
                let cur_bytes = profile.bytes_by_precision[cur];
                let cur_err = profile.error_by_precision[cur];
                for next in (cur + 1)..=2 {
                    let next_bytes = profile.bytes_by_precision[next];
                    let delta_bytes = next_bytes - cur_bytes;
                    if delta_bytes > remaining {
                        continue;
                    }
                    let delta_err = cur_err - profile.error_by_precision[next];
                    if delta_err <= 0.0 {
                        continue;
                    }
                    let gain = if delta_bytes == 0 {
                        f64::INFINITY
                    } else {
                        delta_err / (delta_bytes as f64)
                    };
                    let replace = match best {
                        None => true,
                        Some((b_idx, b_next, b_dbytes, b_derr, b_gain)) => {
                            match gain.total_cmp(&b_gain) {
                                std::cmp::Ordering::Greater => true,
                                std::cmp::Ordering::Less => false,
                                std::cmp::Ordering::Equal => match delta_err.total_cmp(&b_derr) {
                                    std::cmp::Ordering::Greater => true,
                                    std::cmp::Ordering::Less => false,
                                    std::cmp::Ordering::Equal => match delta_bytes.cmp(&b_dbytes) {
                                        std::cmp::Ordering::Less => true,
                                        std::cmp::Ordering::Greater => false,
                                        std::cmp::Ordering::Equal => {
                                            match profile.name.cmp(&profiles[b_idx].name) {
                                                std::cmp::Ordering::Less => true,
                                                std::cmp::Ordering::Greater => false,
                                                std::cmp::Ordering::Equal => next < b_next,
                                            }
                                        }
                                    },
                                },
                            }
                        }
                    };
                    if replace {
                        best = Some((idx, next, delta_bytes, delta_err, gain));
                    }
                }
            }

            let Some((idx, next, delta_bytes, _, _)) = best else {
                break;
            };
            levels[idx] = next;
            total_bytes += delta_bytes;
        }
    }

    let mut total_error = 0.0;
    let mut allocations = Vec::with_capacity(profiles.len());
    for (profile, &level) in profiles.iter().zip(levels.iter()) {
        let bytes = profile.bytes_by_precision[level];
        let error = profile.error_by_precision[level];
        total_error += error;
        allocations.push(TensorAllocation {
            name: profile.name.clone(),
            precision: AllocPrecision::ALL[level],
            bytes,
            error,
        });
    }
    let saturated = levels.iter().all(|&level| level == 2);

    Ok(MixedPrecisionPlan {
        target_bytes,
        total_bytes,
        total_error,
        saturated,
        allocations,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        allocate_mixed_precision_budget, create_run_dir, format_bytes_kb, format_params,
        is_kept_fp16, lexical_normalize, normalize_keep_fp16, normalize_path, parse_keep_fp16,
        write_new_file, AllocPrecision, TensorBudgetProfile,
    };
    use std::fs;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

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

    #[test]
    fn test_lexical_normalize_removes_dot_and_parent_components() {
        let normalized = lexical_normalize(Path::new("./foo/../bar/./baz"));
        assert!(normalized.is_absolute());
        assert!(normalized.ends_with(Path::new("bar").join("baz")));
        assert!(!normalized.components().any(|c| matches!(
            c,
            std::path::Component::CurDir | std::path::Component::ParentDir
        )));
    }

    #[test]
    fn test_normalize_path_resolves_relative_existing_path() {
        let normalized = normalize_path(Path::new("."));
        assert!(normalized.is_absolute());
        assert!(!normalized.components().any(|c| matches!(
            c,
            std::path::Component::CurDir | std::path::Component::ParentDir
        )));
    }

    #[test]
    fn test_create_run_dir_and_write_new_file_avoid_collisions() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("crushml_unique_out_{}_{nanos}", std::process::id()));

        let (id1, p1) = create_run_dir(&dir).unwrap();
        let (id2, p2) = create_run_dir(&dir).unwrap();
        assert_ne!(id1, id2);
        assert_ne!(p1, p2);
        assert!(p1.is_dir());
        assert!(p2.is_dir());

        let file = p1.join("results.json");
        let link = p1.join("results_link.json");
        write_new_file(&file, b"first").unwrap();
        fs::hard_link(&file, &link).unwrap();

        assert!(write_new_file(&file, b"second").is_err());
        assert!(write_new_file(&link, b"second").is_err());
        assert_eq!(fs::read(&file).unwrap(), b"first");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_and_normalize_keep_fp16() {
        assert_eq!(
            parse_keep_fp16("Norm, head, NORM , embeddings").unwrap(),
            vec!["norm", "head", "embeddings"]
        );
        assert!(parse_keep_fp16("").is_err());
        assert!(parse_keep_fp16("   ").is_err());
        assert!(parse_keep_fp16("norm,").is_err());
        assert!(parse_keep_fp16("norm,,head").is_err());

        assert_eq!(
            normalize_keep_fp16(&["Norm, head".into(), "  ".into(), "HEAD,embeddings,".into(),]),
            vec!["norm", "head", "embeddings"]
        );
        let patterns = vec!["norm".to_string(), "head".to_string()];
        assert!(is_kept_fp16(
            "model.layers.0.input_layernorm.weight",
            &patterns
        ));
        assert!(is_kept_fp16("LM_HEAD.weight", &patterns));
        assert!(!is_kept_fp16(
            "model.layers.0.mlp.down_proj.weight",
            &patterns
        ));
        assert!(!is_kept_fp16("head.weight", &[]));
    }

    #[test]
    fn test_allocate_mixed_precision_budget_edge_cases() {
        let empty = allocate_mixed_precision_budget(&[], 1024).unwrap();
        assert_eq!(empty.total_bytes, 0);
        assert_eq!(empty.total_error, 0.0);
        assert!(empty.saturated);
        assert!(empty.allocations.is_empty());

        let profiles = vec![
            TensorBudgetProfile {
                name: "sensitive".into(),
                bytes_by_precision: [100, 200, 400],
                error_by_precision: [10.0, 2.0, 0.1],
            },
            TensorBudgetProfile {
                name: "robust".into(),
                bytes_by_precision: [100, 200, 400],
                error_by_precision: [0.5, 0.2, 0.05],
            },
        ];

        // Infeasible below all-INT4 floor (200).
        let err = allocate_mixed_precision_budget(&profiles, 199).unwrap_err();
        assert!(err.contains("200"));

        // Exact floor assigns all INT4.
        let floor = allocate_mixed_precision_budget(&profiles, 200).unwrap();
        assert!(!floor.saturated);
        assert_eq!(floor.total_bytes, 200);
        assert!(floor
            .allocations
            .iter()
            .all(|a| a.precision == AllocPrecision::Int4));

        // Surplus above all-FP16 (800) saturates to FP16.
        let surplus = allocate_mixed_precision_budget(&profiles, 1200).unwrap();
        assert!(surplus.saturated);
        assert_eq!(surplus.total_bytes, 800);
        assert!(surplus
            .allocations
            .iter()
            .all(|a| a.precision == AllocPrecision::Fp16));

        // Invalid inputs.
        assert!(allocate_mixed_precision_budget(
            &[TensorBudgetProfile {
                name: "  ".into(),
                bytes_by_precision: [1, 2, 4],
                error_by_precision: [1.0, 0.5, 0.1],
            }],
            10,
        )
        .is_err());
        assert!(allocate_mixed_precision_budget(
            &[TensorBudgetProfile {
                name: "bad_bytes".into(),
                bytes_by_precision: [10, 5, 20],
                error_by_precision: [1.0, 0.5, 0.1],
            }],
            100,
        )
        .is_err());
        assert!(allocate_mixed_precision_budget(
            &[TensorBudgetProfile {
                name: "bad_err".into(),
                bytes_by_precision: [10, 20, 40],
                error_by_precision: [f64::NAN, 0.5, 0.1],
            }],
            100,
        )
        .is_err());
        assert!(allocate_mixed_precision_budget(
            &[TensorBudgetProfile {
                name: "neg_err".into(),
                bytes_by_precision: [10, 20, 40],
                error_by_precision: [1.0, -0.1, 0.0],
            }],
            100,
        )
        .is_err());
        assert!(allocate_mixed_precision_budget(
            &[
                TensorBudgetProfile {
                    name: "a".into(),
                    bytes_by_precision: [u64::MAX, u64::MAX, u64::MAX],
                    error_by_precision: [1.0, 0.5, 0.1],
                },
                TensorBudgetProfile {
                    name: "b".into(),
                    bytes_by_precision: [1, 1, 1],
                    error_by_precision: [1.0, 0.5, 0.1],
                },
            ],
            u64::MAX,
        )
        .is_err());
    }

    #[test]
    fn test_allocate_mixed_precision_budget_zero_delta_and_ties() {
        let tied = vec![
            TensorBudgetProfile {
                name: "z_tensor".into(),
                bytes_by_precision: [100, 100, 200], // free INT4->INT8 upgrade!
                error_by_precision: [2.0, 1.0, 0.5],
            },
            TensorBudgetProfile {
                name: "a_tensor".into(),
                bytes_by_precision: [100, 100, 200],
                error_by_precision: [2.0, 1.0, 0.5],
            },
        ];
        // Both free upgrades execute even before spending budget on FP16;
        // then deterministic name tie-breaking picks a_tensor for FP16.
        let plan = allocate_mixed_precision_budget(&tied, 300).unwrap();
        assert_eq!(plan.total_bytes, 300);
        assert_eq!(plan.allocations[0].name, "z_tensor");
        assert_eq!(plan.allocations[0].precision, AllocPrecision::Int8);
        assert_eq!(plan.allocations[1].name, "a_tensor");
        assert_eq!(plan.allocations[1].precision, AllocPrecision::Fp16);
    }
}
