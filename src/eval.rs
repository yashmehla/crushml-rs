//! Optional local BERT embedding loader and in-memory dequantized-weight evaluator.
//!
//! Enabled via `--features eval`. Uses `candle-core`, `candle-nn`, `candle-transformers`,
//! and pure-Rust `tokenizers` (`fancy-regex`, no `onig` or native C++ ONNX Runtime).
//!
//! Every [`EmbeddingBatch`] returned by this module is explicitly labeled with
//! `evaluation_mode: "dequantized_f32_weights"` to reflect that quantized variants
//! (`fp16`, `int8_tensor`, `int8_channel`, `int4_packed`) are quantized and immediately
//! dequantized back to `f32` in memory before running `BertModel` forward passes.
//! This measures numerical fidelity of quantized weights on real text embeddings rather
//! than integer kernel execution or hardware inference latency.
//!
//! # MSRV note
//!
//! Default `crushml` builds (without `eval`) keep the crate MSRV of Rust 1.75.
//! Building with `--features eval` requires a newer Rust toolchain (Rust 1.89+) as
//! required by `candle` / `tokenizers`.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use candle_core::{DType as CandleDType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::engine::{validate_int4_block_size, INT4_BLOCK_SIZE};
use crate::quantize::{
    dequantize_fp16_bytes, dequantize_int4_packed, dequantize_int8, quantize_fp16_bytes,
    quantize_int4_packed_with_clip_search, quantize_int8_symmetric,
};
use crate::safetensors::{read_safetensors, DType, TensorData};

/// Explicit evaluation mode attached to every embedding result.
///
/// Reflects in-memory quantize-then-dequantize weight fidelity rather than
/// integer kernel execution or hardware latency.
pub const EVALUATION_MODE: &str = "dequantized_f32_weights";

/// Weight variant evaluated during BERT embedding generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalVariant {
    #[serde(rename = "fp32_baseline")]
    Fp32,
    Fp16,
    Int8Tensor,
    Int8Channel,
    Int4Packed,
}

impl EvalVariant {
    /// All supported variants in canonical evaluation order.
    pub const ALL: [EvalVariant; 5] = [
        EvalVariant::Fp32,
        EvalVariant::Fp16,
        EvalVariant::Int8Tensor,
        EvalVariant::Int8Channel,
        EvalVariant::Int4Packed,
    ];

    /// Quantized (non-baseline) variants.
    pub const QUANTIZED: [EvalVariant; 4] = [
        EvalVariant::Fp16,
        EvalVariant::Int8Tensor,
        EvalVariant::Int8Channel,
        EvalVariant::Int4Packed,
    ];

    /// Canonical string name matching `crushml` variant reports.
    pub fn as_str(&self) -> &'static str {
        match self {
            EvalVariant::Fp32 => "fp32_baseline",
            EvalVariant::Fp16 => "fp16",
            EvalVariant::Int8Tensor => "int8_tensor",
            EvalVariant::Int8Channel => "int8_channel",
            EvalVariant::Int4Packed => "int4_packed",
        }
    }
}

impl fmt::Display for EvalVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EvalVariant {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "fp32_baseline" => Ok(EvalVariant::Fp32),
            "fp16" => Ok(EvalVariant::Fp16),
            "int8_tensor" => Ok(EvalVariant::Int8Tensor),
            "int8_channel" => Ok(EvalVariant::Int8Channel),
            "int4_packed" => Ok(EvalVariant::Int4Packed),
            other => Err(format!(
                "Unknown eval variant '{other}'. Expected one of: fp32_baseline, fp16, int8_tensor, int8_channel, int4_packed"
            )),
        }
    }
}

/// Token-to-sequence pooling strategy applied to BERT's final hidden states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolingStrategy {
    /// Attention-masked mean pooling (default, matching Sentence-Transformers).
    #[default]
    Mean,
    /// First token (`[CLS]`) representation at sequence index 0.
    Cls,
}

impl PoolingStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            PoolingStrategy::Mean => "mean",
            PoolingStrategy::Cls => "cls",
        }
    }
}

impl fmt::Display for PoolingStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PoolingStrategy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mean" => Ok(PoolingStrategy::Mean),
            "cls" => Ok(PoolingStrategy::Cls),
            other => Err(format!(
                "Unknown pooling strategy '{other}'. Expected 'mean' or 'cls'"
            )),
        }
    }
}

/// Configuration for BERT embedding generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalConfig {
    pub pooling: PoolingStrategy,
    pub normalize: bool,
    pub int4_block_size: usize,
    #[serde(default)]
    pub int4_clip_search: bool,
    pub max_length: Option<usize>,
    /// Maximum number of texts per forward pass. None processes all texts together.
    pub batch_size: Option<usize>,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            pooling: PoolingStrategy::Mean,
            normalize: true,
            int4_block_size: INT4_BLOCK_SIZE,
            int4_clip_search: false,
            max_length: None,
            batch_size: None,
        }
    }
}

/// Embedding output for a single [`EvalVariant`] over a batch of input texts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingBatch {
    pub evaluation_mode: String,
    pub variant: EvalVariant,
    pub pooling: PoolingStrategy,
    pub normalized: bool,
    pub dim: usize,
    pub embeddings: Vec<Vec<f32>>,
}

/// Local BERT embedding model loaded from a directory containing `config.json`,
/// `tokenizer.json`, and `model.safetensors` (or a sharded `model.safetensors.index.json`
/// checkpoint).
pub struct BertEmbeddingModel {
    config: BertConfig,
    tokenizer: Tokenizer,
    base_tensors: Vec<TensorData>,
    device: Device,
}

impl BertEmbeddingModel {
    /// Load a BERT model directory from disk.
    ///
    /// Expects `config.json`, `tokenizer.json`, and either `model.safetensors`
    /// or a sharded `model.safetensors.index.json` checkpoint readable by
    /// [`crate::safetensors::CheckpointReader`].
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        if !model_dir.is_dir() {
            return Err(format!(
                "Model directory {} does not exist or is not a directory",
                model_dir.display()
            ));
        }

        let config_path = model_dir.join("config.json");
        let config_text = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read {}: {e}", config_path.display()))?;
        let config: BertConfig = serde_json::from_str(&config_text)
            .map_err(|e| format!("Invalid BERT config {}: {e}", config_path.display()))?;

        let tokenizer_path = model_dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            return Err(format!(
                "Tokenizer file {} not found",
                tokenizer_path.display()
            ));
        }
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| format!("Failed to load tokenizer {}: {e}", tokenizer_path.display()))?;

        let checkpoint_path = resolve_checkpoint_path(model_dir)?;
        let base_tensors = read_safetensors(&checkpoint_path)?;

        Ok(Self {
            config,
            tokenizer,
            base_tensors,
            device: Device::Cpu,
        })
    }

    /// Loaded BERT architecture configuration.
    pub fn config(&self) -> &BertConfig {
        &self.config
    }

    /// Number of tensors loaded from the checkpoint.
    pub fn tensor_count(&self) -> usize {
        self.base_tensors.len()
    }

    /// Build the in-memory candle tensor map for `variant`.
    ///
    /// Every floating-point tensor is decoded to `f32`, quantized and immediately
    /// dequantized in memory using `src/quantize.rs` helpers (preserving exact original
    /// shapes and element counts), and wrapped as an `F32` candle [`Tensor`].
    pub fn build_variant_tensors(
        &self,
        variant: EvalVariant,
        int4_block_size: usize,
    ) -> Result<HashMap<String, Tensor>, String> {
        self.build_variant_tensors_with_clip_search(variant, int4_block_size, false)
    }

    /// Build the in-memory candle tensor map for `variant`, optionally using MSE-optimal
    /// INT4 clipping search when `variant` is [`EvalVariant::Int4Packed`].
    pub fn build_variant_tensors_with_clip_search(
        &self,
        variant: EvalVariant,
        int4_block_size: usize,
        int4_clip_search: bool,
    ) -> Result<HashMap<String, Tensor>, String> {
        validate_int4_block_size(int4_block_size)?;

        let mut map = HashMap::with_capacity(self.base_tensors.len());
        for tensor in &self.base_tensors {
            if tensor.dtype.is_float() {
                let f32_values = tensor.to_f32()?;
                let dequantized = dequantize_variant_weights(
                    &f32_values,
                    &tensor.shape,
                    variant,
                    int4_block_size,
                    int4_clip_search,
                );
                let expected = tensor.numel();
                if dequantized.len() != expected {
                    return Err(format!(
                        "Tensor '{}' element count changed after {} dequantization: expected {expected}, got {}",
                        tensor.name,
                        variant.as_str(),
                        dequantized.len()
                    ));
                }
                let candle_tensor =
                    Tensor::from_vec(dequantized, tensor.shape.as_slice(), &self.device).map_err(
                        |e| format!("Failed to build candle tensor '{}': {e}", tensor.name),
                    )?;
                map.insert(tensor.name.clone(), candle_tensor);
            } else if let Some(candle_tensor) = non_float_tensor_to_candle(tensor, &self.device)? {
                map.insert(tensor.name.clone(), candle_tensor);
            }
        }
        Ok(map)
    }

    /// Measure where the weights of `variant` differ from the FP32 baseline.
    ///
    /// See [`attribute_layer_drift`] for the meaning of the numbers.
    pub fn layer_drift(
        &self,
        variant: EvalVariant,
        eval_cfg: &EvalConfig,
    ) -> Result<LayerDriftReport, String> {
        let baseline = self.build_variant_tensors(EvalVariant::Fp32, eval_cfg.int4_block_size)?;
        let candidate = self.build_variant_tensors_with_clip_search(
            variant,
            eval_cfg.int4_block_size,
            eval_cfg.int4_clip_search,
        )?;
        attribute_layer_drift(&baseline, &candidate)
    }

    /// Generate embeddings for `texts` using `variant` weights.
    pub fn embed<S: AsRef<str>>(
        &self,
        texts: &[S],
        variant: EvalVariant,
        eval_cfg: &EvalConfig,
    ) -> Result<EmbeddingBatch, String> {
        validate_embed_config(eval_cfg)?;

        if texts.is_empty() {
            return Ok(self.embedding_batch(variant, eval_cfg, Vec::new()));
        }

        let model = self.build_variant_model(variant, eval_cfg)?;
        self.embed_with(&model, texts, variant, eval_cfg)
    }

    /// Embed the corpus and then the queries with one shared model, so the weights
    /// are only prepared once. The model is freed when this returns.
    fn embed_pair(
        &self,
        corpus: &[String],
        queries: &[String],
        variant: EvalVariant,
        eval_cfg: &EvalConfig,
    ) -> Result<(EmbeddingBatch, EmbeddingBatch), String> {
        validate_embed_config(eval_cfg)?;

        let model = self.build_variant_model(variant, eval_cfg)?;
        let corpus = self.embed_with(&model, corpus, variant, eval_cfg)?;
        let queries = self.embed_with(&model, queries, variant, eval_cfg)?;
        Ok((corpus, queries))
    }

    /// Quantize, dequantize and load the weights for `variant` into a `BertModel`.
    fn build_variant_model(
        &self,
        variant: EvalVariant,
        eval_cfg: &EvalConfig,
    ) -> Result<BertModel, String> {
        #[cfg(test)]
        tests::record_model_build(variant);

        let tensors = self.build_variant_tensors_with_clip_search(
            variant,
            eval_cfg.int4_block_size,
            eval_cfg.int4_clip_search,
        )?;
        let vb = VarBuilder::from_tensors(tensors, CandleDType::F32, &self.device);
        BertModel::load(vb, &self.config).map_err(|e| {
            format!(
                "Failed to construct BertModel for {}: {e}",
                variant.as_str()
            )
        })
    }

    /// Run `texts` through an already built `variant` model.
    fn embed_with<S: AsRef<str>>(
        &self,
        model: &BertModel,
        texts: &[S],
        variant: EvalVariant,
        eval_cfg: &EvalConfig,
    ) -> Result<EmbeddingBatch, String> {
        // Reuse the loaded model across chunks. Each chunk is padded only to its
        // own longest sequence, and extending in order preserves input indices.
        let batch_size = eval_cfg.batch_size.unwrap_or(texts.len()).max(1);
        let mut embeddings = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(batch_size) {
            let (input_ids, token_type_ids, attention_mask) =
                self.encode_batch(chunk, eval_cfg.max_length)?;
            let hidden_states = model
                .forward(&input_ids, &token_type_ids, Some(&attention_mask))
                .map_err(|e| format!("BERT forward pass failed for {}: {e}", variant.as_str()))?;
            let pooled = match eval_cfg.pooling {
                PoolingStrategy::Mean => masked_mean_pool(&hidden_states, &attention_mask)?,
                PoolingStrategy::Cls => cls_pool(&hidden_states)?,
            };
            let final_tensor = if eval_cfg.normalize {
                l2_normalize_rows(&pooled)?
            } else {
                pooled
            };
            let rows = final_tensor
                .to_vec2::<f32>()
                .map_err(|e| format!("Failed to extract embedding vectors: {e}"))?;
            embeddings.extend(rows);
        }

        Ok(self.embedding_batch(variant, eval_cfg, embeddings))
    }

    fn embedding_batch(
        &self,
        variant: EvalVariant,
        eval_cfg: &EvalConfig,
        embeddings: Vec<Vec<f32>>,
    ) -> EmbeddingBatch {
        EmbeddingBatch {
            evaluation_mode: EVALUATION_MODE.to_string(),
            variant,
            pooling: eval_cfg.pooling,
            normalized: eval_cfg.normalize,
            dim: self.config.hidden_size,
            embeddings,
        }
    }

    /// Generate embeddings for the FP32 baseline and all four quantized variants.
    pub fn embed_all_variants<S: AsRef<str>>(
        &self,
        texts: &[S],
        eval_cfg: &EvalConfig,
    ) -> Result<Vec<EmbeddingBatch>, String> {
        let mut results = Vec::with_capacity(EvalVariant::ALL.len());
        for variant in EvalVariant::ALL {
            results.push(self.embed(texts, variant, eval_cfg)?);
        }
        Ok(results)
    }

    fn encode_batch<S: AsRef<str>>(
        &self,
        texts: &[S],
        max_length_override: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), String> {
        let max_len = match max_length_override {
            Some(0) => return Err("max_length must be at least 1".to_string()),
            Some(n) => n.min(self.config.max_position_embeddings),
            None => self.config.max_position_embeddings,
        }
        .max(1);

        let mut encoded = Vec::with_capacity(texts.len());
        let mut batch_seq_len = 1usize;

        for text in texts {
            let enc = self
                .tokenizer
                .encode(text.as_ref(), true)
                .map_err(|e| format!("Tokenization failed: {e}"))?;
            let len = enc.get_ids().len().min(max_len);
            if len > batch_seq_len {
                batch_seq_len = len;
            }
            encoded.push(enc);
        }

        let batch_size = encoded.len();
        let pad_id = self.config.pad_token_id as u32;
        let total = batch_size * batch_seq_len;
        let mut ids_flat = Vec::with_capacity(total);
        let mut type_ids_flat = Vec::with_capacity(total);
        let mut mask_flat = Vec::with_capacity(total);

        for enc in &encoded {
            let ids = enc.get_ids();
            let type_ids = enc.get_type_ids();
            let mask = enc.get_attention_mask();
            let len = ids.len().min(batch_seq_len);

            ids_flat.extend_from_slice(&ids[..len]);
            if type_ids.len() >= len {
                type_ids_flat.extend_from_slice(&type_ids[..len]);
            } else {
                type_ids_flat.resize(type_ids_flat.len() + len, 0);
            }
            if mask.len() >= len {
                mask_flat.extend_from_slice(&mask[..len]);
            } else {
                mask_flat.resize(mask_flat.len() + len, 1);
            }

            let pad_count = batch_seq_len - len;
            if pad_count > 0 {
                ids_flat.resize(ids_flat.len() + pad_count, pad_id);
                type_ids_flat.resize(type_ids_flat.len() + pad_count, 0);
                mask_flat.resize(mask_flat.len() + pad_count, 0);
            }
        }

        let input_ids = Tensor::from_vec(ids_flat, (batch_size, batch_seq_len), &self.device)
            .map_err(|e| format!("Failed to build input_ids tensor: {e}"))?;
        let token_type_ids =
            Tensor::from_vec(type_ids_flat, (batch_size, batch_seq_len), &self.device)
                .map_err(|e| format!("Failed to build token_type_ids tensor: {e}"))?;
        let attention_mask = Tensor::from_vec(mask_flat, (batch_size, batch_seq_len), &self.device)
            .map_err(|e| format!("Failed to build attention_mask tensor: {e}"))?;

        Ok((input_ids, token_type_ids, attention_mask))
    }
}

/// Apply masked mean pooling over token hidden states of shape `[batch, seq_len, hidden_size]`
/// using an `attention_mask` of shape `[batch, seq_len]`.
pub fn masked_mean_pool(hidden_states: &Tensor, attention_mask: &Tensor) -> Result<Tensor, String> {
    let mask = attention_mask
        .to_dtype(CandleDType::F32)
        .map_err(|e| format!("Failed to cast attention_mask to F32: {e}"))?
        .unsqueeze(2)
        .map_err(|e| format!("Failed to unsqueeze attention_mask: {e}"))?;
    let masked = hidden_states
        .broadcast_mul(&mask)
        .map_err(|e| format!("Failed to mask hidden states: {e}"))?;
    let summed = masked
        .sum(1)
        .map_err(|e| format!("Failed to sum masked hidden states: {e}"))?;
    let denom = mask
        .sum(1)
        .map_err(|e| format!("Failed to sum attention_mask: {e}"))?
        .clamp(1e-9_f64, f64::MAX)
        .map_err(|e| format!("Failed to clamp attention_mask sum: {e}"))?;
    summed
        .broadcast_div(&denom)
        .map_err(|e| format!("Failed to divide masked sum by token counts: {e}"))
}

/// Extract the `[CLS]` token representation (index 0 along the sequence dimension) from
/// hidden states of shape `[batch, seq_len, hidden_size]`.
pub fn cls_pool(hidden_states: &Tensor) -> Result<Tensor, String> {
    hidden_states
        .i((.., 0, ..))
        .map_err(|e| format!("Failed to extract CLS token representation: {e}"))
}

/// L2-normalize each row of a 2D `[batch, hidden_size]` tensor.
///
/// Zero-norm rows are safely clamped to `1e-12` to avoid `NaN` outputs.
pub fn l2_normalize_rows(embeddings: &Tensor) -> Result<Tensor, String> {
    let norms = embeddings
        .sqr()
        .map_err(|e| format!("Failed to square embeddings: {e}"))?
        .sum_keepdim(1)
        .map_err(|e| format!("Failed to sum squared embeddings: {e}"))?
        .sqrt()
        .map_err(|e| format!("Failed to take square root for L2 norm: {e}"))?
        .clamp(1e-12_f64, f64::MAX)
        .map_err(|e| format!("Failed to clamp L2 norms: {e}"))?;
    embeddings
        .broadcast_div(&norms)
        .map_err(|e| format!("Failed to L2-normalize embeddings: {e}"))
}

fn validate_embed_config(eval_cfg: &EvalConfig) -> Result<(), String> {
    validate_int4_block_size(eval_cfg.int4_block_size)?;
    if eval_cfg.batch_size == Some(0) {
        return Err("batch_size must be at least 1".to_string());
    }
    Ok(())
}

fn resolve_checkpoint_path(model_dir: &Path) -> Result<PathBuf, String> {
    let single = model_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(single);
    }
    let sharded = model_dir.join("model.safetensors.index.json");
    if sharded.is_file() {
        return Ok(sharded);
    }
    Err(format!(
        "Model directory {} contains neither model.safetensors nor model.safetensors.index.json",
        model_dir.display()
    ))
}

fn dequantize_variant_weights(
    weights: &[f32],
    shape: &[usize],
    variant: EvalVariant,
    int4_block_size: usize,
    int4_clip_search: bool,
) -> Vec<f32> {
    match variant {
        EvalVariant::Fp32 => weights.to_vec(),
        EvalVariant::Fp16 => {
            let q = quantize_fp16_bytes(weights);
            dequantize_fp16_bytes(&q)
        }
        EvalVariant::Int8Tensor => {
            let q = quantize_int8_symmetric(weights, shape, false);
            dequantize_int8(&q, shape)
        }
        EvalVariant::Int8Channel => {
            let q = quantize_int8_symmetric(weights, shape, true);
            dequantize_int8(&q, shape)
        }
        EvalVariant::Int4Packed => {
            let q =
                quantize_int4_packed_with_clip_search(weights, int4_block_size, int4_clip_search);
            dequantize_int4_packed(&q, int4_block_size)
        }
    }
}

fn non_float_tensor_to_candle(
    tensor: &TensorData,
    device: &Device,
) -> Result<Option<Tensor>, String> {
    match tensor.dtype {
        DType::I64 => {
            if tensor.raw.len() % 8 != 0 {
                return Err(format!(
                    "Tensor '{}' has invalid I64 byte length {}",
                    tensor.name,
                    tensor.raw.len()
                ));
            }
            let vals: Vec<i64> = tensor
                .raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            let t = Tensor::from_vec(vals, tensor.shape.as_slice(), device)
                .map_err(|e| format!("Failed to build I64 tensor '{}': {e}", tensor.name))?;
            Ok(Some(t))
        }
        DType::U32 => {
            if tensor.raw.len() % 4 != 0 {
                return Err(format!(
                    "Tensor '{}' has invalid U32 byte length {}",
                    tensor.name,
                    tensor.raw.len()
                ));
            }
            let vals: Vec<u32> = tensor
                .raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let t = Tensor::from_vec(vals, tensor.shape.as_slice(), device)
                .map_err(|e| format!("Failed to build U32 tensor '{}': {e}", tensor.name))?;
            Ok(Some(t))
        }
        DType::U8 => {
            let t = Tensor::from_vec(tensor.raw.clone(), tensor.shape.as_slice(), device)
                .map_err(|e| format!("Failed to build U8 tensor '{}': {e}", tensor.name))?;
            Ok(Some(t))
        }
        _ => Ok(None),
    }
}

/// Weight drift of one part of a BERT model, from [`attribute_layer_drift`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentDrift {
    /// `embeddings`, `encoder.layer.<N>`, `encoder`, `pooler`, or `other`.
    pub component: String,
    /// Number of compared weights.
    pub numel: usize,
    /// Cosine similarity between the baseline and the candidate weights of this part.
    pub cosine_similarity: f64,
    /// Root mean squared error over the weights of this part.
    pub rmse: f64,
    /// Share (`0.0..=1.0`) of the model's total squared error, the sum behind its RMSE.
    pub squared_error_share: f64,
    /// Share (`0.0..=1.0`) of the model's total cosine error (`1 - cosine_similarity`).
    pub cosine_error_share: f64,
}

/// Where two sets of BERT weights differ, from [`attribute_layer_drift`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerDriftReport {
    /// Always [`EVALUATION_MODE`]: the numbers compare dequantized `f32` weights.
    pub evaluation_mode: String,
    /// Cosine similarity over all weights of the model.
    pub cosine_similarity: f64,
    /// Root mean squared error over all weights of the model.
    pub rmse: f64,
    /// Embeddings, each encoder layer and pooler, with the largest squared error first.
    pub layers: Vec<ComponentDrift>,
    /// The same drift with all encoder layers added up, also largest first.
    pub groups: Vec<ComponentDrift>,
}

/// Sums from which every drift number is computed. They can be added up across tensors.
#[derive(Debug, Clone, Copy, Default)]
struct DriftSums {
    numel: usize,
    dot: f64,
    baseline_sq: f64,
    candidate_sq: f64,
    error_sq: f64,
}

impl DriftSums {
    fn add(&mut self, other: &DriftSums) {
        self.numel += other.numel;
        self.dot += other.dot;
        self.baseline_sq += other.baseline_sq;
        self.candidate_sq += other.candidate_sq;
        self.error_sq += other.error_sq;
    }

    fn rmse(&self) -> f64 {
        if self.numel == 0 {
            0.0
        } else {
            (self.error_sq / self.numel as f64).sqrt()
        }
    }

    fn cosine_similarity(&self) -> f64 {
        if self.error_sq == 0.0 {
            1.0
        } else if self.baseline_sq == 0.0 || self.candidate_sq == 0.0 {
            0.0
        } else {
            (self.dot / (self.baseline_sq.sqrt() * self.candidate_sq.sqrt())).clamp(-1.0, 1.0)
        }
    }

    /// What this part adds to `1 - cosine` of the whole model.
    ///
    /// With both models scaled to length 1, `1 - cosine` is half of their squared
    /// distance, and a squared distance can be added up part by part.
    fn cosine_error(&self, total: &DriftSums) -> f64 {
        if total.baseline_sq == 0.0 || total.candidate_sq == 0.0 {
            return 0.0;
        }
        let scale = (total.baseline_sq / total.candidate_sq).sqrt();
        let distance_sq =
            self.baseline_sq - 2.0 * scale * self.dot + scale * scale * self.candidate_sq;
        (distance_sq / (2.0 * total.baseline_sq)).max(0.0)
    }
}

/// Encoder layer, embeddings or pooler that a tensor belongs to, with or without a
/// prefix such as `bert.`.
fn bert_component(tensor_name: &str) -> String {
    let parts: Vec<&str> = tensor_name.split('.').collect();
    for (i, part) in parts.iter().enumerate() {
        match *part {
            "encoder" if parts.get(i + 1) == Some(&"layer") => {
                if let Some(index) = parts.get(i + 2).and_then(|p| p.parse::<usize>().ok()) {
                    return format!("encoder.layer.{index}");
                }
            }
            "embeddings" | "pooler" => return part.to_string(),
            _ => {}
        }
    }
    "other".to_string()
}

fn component_drifts(parts: HashMap<String, DriftSums>, total: &DriftSums) -> Vec<ComponentDrift> {
    let cosine_error: f64 = parts.values().map(|p| p.cosine_error(total)).sum();
    let share = |part: f64, whole: f64| if whole > 0.0 { part / whole } else { 0.0 };
    let mut drifts: Vec<ComponentDrift> = parts
        .into_iter()
        .map(|(component, sums)| ComponentDrift {
            component,
            numel: sums.numel,
            cosine_similarity: sums.cosine_similarity(),
            rmse: sums.rmse(),
            squared_error_share: share(sums.error_sq, total.error_sq),
            cosine_error_share: share(sums.cosine_error(total), cosine_error),
        })
        .collect();
    drifts.sort_by(|a, b| {
        b.squared_error_share
            .total_cmp(&a.squared_error_share)
            .then_with(|| a.component.cmp(&b.component))
    });
    drifts
}

/// Compare two sets of BERT weights and show which part of the model differs most.
///
/// Both maps usually come from [`BertEmbeddingModel::build_variant_tensors`]. Every `F32`
/// tensor is compared with the one of the same name, and the errors are added up for the
/// embeddings, each encoder layer and the pooler. The shares of all parts add up to 1,
/// unless the weights are equal. A large part such as the embeddings can have the largest
/// share with a small error per weight, so look at `rmse` as well.
///
/// This measures the weights only. How much a weight error changes the final embeddings
/// also depends on the layer and the input.
pub fn attribute_layer_drift(
    baseline: &HashMap<String, Tensor>,
    candidate: &HashMap<String, Tensor>,
) -> Result<LayerDriftReport, String> {
    if let Some(name) = candidate.keys().find(|name| !baseline.contains_key(*name)) {
        return Err(format!("Tensor '{name}' is missing in the baseline"));
    }

    // In name order, so that the rounding of the sums does not change between runs.
    let mut names: Vec<&String> = baseline.keys().collect();
    names.sort();

    let mut total = DriftSums::default();
    let mut layers: HashMap<String, DriftSums> = HashMap::new();
    let mut groups: HashMap<String, DriftSums> = HashMap::new();
    for name in names {
        let a = &baseline[name];
        let b = candidate
            .get(name)
            .ok_or_else(|| format!("Tensor '{name}' is missing in the candidate"))?;
        if a.dims() != b.dims() || a.dtype() != b.dtype() {
            return Err(format!(
                "Tensor '{name}' differs in shape or type: {:?} {:?} and {:?} {:?}",
                a.dtype(),
                a.dims(),
                b.dtype(),
                b.dims()
            ));
        }
        if a.dtype() != CandleDType::F32 {
            continue;
        }

        let sums = tensor_drift(a, b).map_err(|e| format!("Failed to read '{name}': {e}"))?;
        if !(sums.baseline_sq + sums.candidate_sq + sums.error_sq).is_finite() {
            return Err(format!("Tensor '{name}' contains NaN or infinite values"));
        }
        let component = bert_component(name);
        let group = component.split('.').next().unwrap_or_default().to_string();
        total.add(&sums);
        layers.entry(component).or_default().add(&sums);
        groups.entry(group).or_default().add(&sums);
    }

    Ok(LayerDriftReport {
        evaluation_mode: EVALUATION_MODE.to_string(),
        cosine_similarity: total.cosine_similarity(),
        rmse: total.rmse(),
        layers: component_drifts(layers, &total),
        groups: component_drifts(groups, &total),
    })
}

fn tensor_drift(a: &Tensor, b: &Tensor) -> candle_core::Result<DriftSums> {
    let a = a.flatten_all()?.to_vec1::<f32>()?;
    let b = b.flatten_all()?.to_vec1::<f32>()?;
    let mut sums = DriftSums {
        numel: a.len(),
        ..DriftSums::default()
    };
    for (&x, &y) in a.iter().zip(&b) {
        let (x, y) = (f64::from(x), f64::from(y));
        sums.dot += x * y;
        sums.baseline_sq += x * x;
        sums.candidate_sq += y * y;
        sums.error_sq += (x - y) * (x - y);
    }
    Ok(sums)
}

/// Default top-k cutoff for retrieval evaluation (`recall@10`).
pub const DEFAULT_TOP_K: usize = 10;

/// Maximum number of most-changed queries reported per variant.
pub const WORST_QUERIES_LIMIT: usize = 5;

/// A single ranked corpus document and its cosine similarity score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedDoc {
    pub corpus_index: usize,
    pub score: f64,
}

/// Per-query retrieval comparison between FP32 baseline and a candidate variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryChangeReport {
    pub query_index: usize,
    pub query: String,
    pub recall_at_k: f64,
    /// Reciprocal rank of the FP32 top document (mean across queries in the variant report).
    #[serde(default)]
    pub mrr_at_k: f64,
    /// Rank-graded NDCG relative to FP32 top-k (mean across queries in the variant report).
    #[serde(default)]
    pub ndcg_at_k: f64,
    pub mean_rank_displacement: f64,
    pub fp32_top_k: Vec<RankedDoc>,
    pub variant_top_k: Vec<RankedDoc>,
}

/// Retrieval evaluation summary for a single [`EvalVariant`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantRetrievalReport {
    pub variant: EvalVariant,
    pub recall_at_k: f64,
    /// Reciprocal rank of the FP32 top document (mean across queries in the variant report).
    #[serde(default)]
    pub mrr_at_k: f64,
    /// Rank-graded NDCG relative to FP32 top-k (mean across queries in the variant report).
    #[serde(default)]
    pub ndcg_at_k: f64,
    pub mean_rank_displacement: f64,
    pub worst_queries: Vec<QueryChangeReport>,
}

/// End-to-end retrieval evaluation report emitted by `crushml eval`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalEvalReport {
    pub evaluation_mode: String,
    pub model_dir: String,
    pub corpus_size: usize,
    pub query_count: usize,
    pub k: usize,
    pub metric_label: String,
    pub pooling: PoolingStrategy,
    pub baseline_variant: EvalVariant,
    pub baseline_self_recall: f64,
    pub variants: Vec<VariantRetrievalReport>,
    pub min_recall: Option<f64>,
    pub passed: bool,
    pub failing_variants: Vec<EvalVariant>,
}

impl RetrievalEvalReport {
    /// Render the ranked results as a Markdown summary for CI.
    pub fn markdown(&self) -> String {
        use std::fmt::Write;
        let mut out = format!(
            "## Retrieval evaluation\n\n`evaluation_mode: {}`\n\n",
            self.evaluation_mode
        );
        writeln!(
            out,
            "| Variant | {} | Mean rank displacement |",
            self.metric_label
        )
        .unwrap();
        out.push_str("| --- | ---: | ---: |\n");
        for v in &self.variants {
            writeln!(
                out,
                "| `{}` | {:.4} | {:.4} |",
                v.variant, v.recall_at_k, v.mean_rank_displacement
            )
            .unwrap();
        }
        for v in &self.variants {
            writeln!(
                out,
                "\n### Worst {} changed queries for `{}`\n",
                v.worst_queries.len(),
                v.variant
            )
            .unwrap();
            for q in &v.worst_queries {
                // Keep user text on one line and escape Markdown punctuation.
                let mut query = String::new();
                for c in q.query.chars() {
                    if c.is_ascii_punctuation() {
                        query.push('\\');
                    }
                    query.push(if c.is_control() { ' ' } else { c });
                }
                writeln!(
                    out,
                    "* q{}: {} ({} {:.4}, mean rank displacement {:.4})",
                    q.query_index,
                    query,
                    self.metric_label,
                    q.recall_at_k,
                    q.mean_rank_displacement
                )
                .unwrap();
            }
        }
        out
    }
}

/// Read all non-empty trimmed lines from a UTF-8 text file.
pub fn read_non_empty_lines(path: &Path, label: &str) -> Result<Vec<String>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {label} file {}: {e}", path.display()))?;
    let lines: Vec<String> = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if lines.is_empty() {
        return Err(format!(
            "{label} file {} contains no non-empty lines",
            path.display()
        ));
    }
    Ok(lines)
}

/// Compute exact cosine similarity between two `f32` vectors in `f64` precision.
pub fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return 0.0;
    }
    let score = dot / denom;
    if score.is_finite() {
        score
    } else {
        0.0
    }
}

/// Rank all corpus documents for a single query embedding by cosine similarity descending,
/// tie-broken deterministically by `corpus_index` ascending.
pub fn rank_corpus_for_query(query: &[f32], corpus: &[Vec<f32>]) -> Vec<RankedDoc> {
    let mut ranked: Vec<RankedDoc> = corpus
        .iter()
        .enumerate()
        .map(|(corpus_index, doc)| RankedDoc {
            corpus_index,
            score: cosine_similarity_f32(query, doc),
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.corpus_index.cmp(&b.corpus_index))
    });
    ranked
}

/// Score the FP32 top document's reciprocal rank and rank-graded NDCG.
/// Both slices are already truncated to k and contain unique corpus indices.
/// For NDCG, FP32 rank r (1-based) has linear gain k_eff - r + 1, where
/// k_eff is the FP32 slice length; documents outside it have zero gain.
/// DCG discounts each gain by log2(variant_rank + 1), and ideal DCG uses FP32 order.
/// Empty reference or candidate rankings receive zero for both metrics.
fn ranking_metrics(fp32_top_k: &[RankedDoc], variant_top_k: &[RankedDoc]) -> (f64, f64) {
    let Some(top_doc) = fp32_top_k.first() else {
        return (0.0, 0.0);
    };
    let reciprocal_rank = variant_top_k
        .iter()
        .position(|doc| doc.corpus_index == top_doc.corpus_index)
        .map_or(0.0, |rank| 1.0 / (rank + 1) as f64);

    let gains: HashMap<usize, f64> = fp32_top_k
        .iter()
        .enumerate()
        .map(|(rank, doc)| (doc.corpus_index, (fp32_top_k.len() - rank) as f64))
        .collect();
    let discounted_gain = |rank: usize, gain: f64| gain / (rank as f64 + 2.0).log2();
    let ideal_dcg: f64 = fp32_top_k
        .iter()
        .enumerate()
        .map(|(rank, doc)| discounted_gain(rank, gains[&doc.corpus_index]))
        .sum();
    let dcg: f64 = variant_top_k
        .iter()
        .enumerate()
        .map(|(rank, doc)| {
            discounted_gain(rank, gains.get(&doc.corpus_index).copied().unwrap_or(0.0))
        })
        .sum();
    // The reference is nonempty, so ideal_dcg is positive. Clamp only numerical
    // roundoff; valid rankings are unique and the FP32 order maximizes DCG.
    (reciprocal_rank, (dcg / ideal_dcg).clamp(0.0, 1.0))
}

/// Compare full corpus rankings of a candidate variant against FP32 baseline rankings
/// and produce `recall@k`, `MRR@k`, `NDCG@k`, mean rank displacement, and the
/// worst-5 changed queries (ordered by recall and displacement as before).
pub fn evaluate_variant_retrieval(
    variant: EvalVariant,
    queries: &[String],
    fp32_rankings: &[Vec<RankedDoc>],
    variant_rankings: &[Vec<RankedDoc>],
    k: usize,
) -> VariantRetrievalReport {
    let query_count = queries.len();
    let mut query_reports = Vec::with_capacity(query_count);
    let mut total_recall = 0.0_f64;
    let mut total_mrr = 0.0_f64;
    let mut total_ndcg = 0.0_f64;
    let mut total_displacement = 0.0_f64;

    for (q_idx, query_text) in queries.iter().enumerate() {
        let fp32_full = &fp32_rankings[q_idx];
        let var_full = &variant_rankings[q_idx];
        let fp32_top_k: Vec<RankedDoc> = fp32_full.iter().take(k).cloned().collect();
        let var_top_k: Vec<RankedDoc> = var_full.iter().take(k).cloned().collect();

        let mut var_top_set = std::collections::HashSet::with_capacity(k);
        for doc in &var_top_k {
            var_top_set.insert(doc.corpus_index);
        }
        let hits = fp32_top_k
            .iter()
            .filter(|doc| var_top_set.contains(&doc.corpus_index))
            .count();
        let query_recall = if k == 0 { 0.0 } else { hits as f64 / k as f64 };
        let (query_mrr, query_ndcg) = ranking_metrics(&fp32_top_k, &var_top_k);

        let mut var_rank_by_doc = vec![var_full.len(); var_full.len()];
        for (rank, doc) in var_full.iter().enumerate() {
            if doc.corpus_index < var_rank_by_doc.len() {
                var_rank_by_doc[doc.corpus_index] = rank;
            }
        }
        let disp_sum: f64 = fp32_top_k
            .iter()
            .enumerate()
            .map(|(fp32_rank, doc)| {
                let var_rank = var_rank_by_doc
                    .get(doc.corpus_index)
                    .copied()
                    .unwrap_or(var_full.len());
                (fp32_rank as isize - var_rank as isize).unsigned_abs() as f64
            })
            .sum();
        let mean_rank_displacement = if k == 0 { 0.0 } else { disp_sum / k as f64 };

        total_recall += query_recall;
        total_mrr += query_mrr;
        total_ndcg += query_ndcg;
        total_displacement += mean_rank_displacement;

        query_reports.push(QueryChangeReport {
            query_index: q_idx,
            query: query_text.clone(),
            recall_at_k: query_recall,
            mrr_at_k: query_mrr,
            ndcg_at_k: query_ndcg,
            mean_rank_displacement,
            fp32_top_k,
            variant_top_k: var_top_k,
        });
    }

    query_reports.sort_by(|a, b| {
        a.recall_at_k
            .total_cmp(&b.recall_at_k)
            .then_with(|| {
                b.mean_rank_displacement
                    .total_cmp(&a.mean_rank_displacement)
            })
            .then_with(|| a.query_index.cmp(&b.query_index))
    });
    query_reports.truncate(WORST_QUERIES_LIMIT);

    let recall_at_k = if query_count == 0 {
        0.0
    } else {
        total_recall / query_count as f64
    };
    let mean_rank_displacement = if query_count == 0 {
        0.0
    } else {
        total_displacement / query_count as f64
    };

    VariantRetrievalReport {
        variant,
        recall_at_k,
        mrr_at_k: if query_count == 0 {
            0.0
        } else {
            total_mrr / query_count as f64
        },
        ndcg_at_k: if query_count == 0 {
            0.0
        } else {
            total_ndcg / query_count as f64
        },
        mean_rank_displacement,
        worst_queries: query_reports,
    }
}

/// Run end-to-end retrieval evaluation for `model_dir` over `corpus` and `queries`.
///
/// Always computes the FP32 baseline first, then evaluates either `selected_variant`
/// or all quantized variants (`fp16`, `int8_tensor`, `int8_channel`, `int4_packed`)
/// using in-memory dequantized weights (`evaluation_mode: "dequantized_f32_weights"`).
pub fn evaluate_retrieval(
    model_dir: &Path,
    corpus: &[String],
    queries: &[String],
    selected_variant: Option<EvalVariant>,
    config: &EvalConfig,
    min_recall: Option<f64>,
) -> Result<RetrievalEvalReport, String> {
    if corpus.is_empty() {
        return Err("Corpus must contain at least one non-empty line".to_string());
    }
    if queries.is_empty() {
        return Err("Queries must contain at least one non-empty line".to_string());
    }
    if let Some(threshold) = min_recall {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(format!(
                "--min-recall must be finite and between 0.0 and 1.0, got {threshold}"
            ));
        }
    }

    let model = BertEmbeddingModel::from_dir(model_dir)?;
    let k = DEFAULT_TOP_K.min(corpus.len());
    let metric_label = format!("recall@{k}");

    let (fp32_corpus, fp32_queries) =
        model.embed_pair(corpus, queries, EvalVariant::Fp32, config)?;
    let fp32_rankings: Vec<Vec<RankedDoc>> = fp32_queries
        .embeddings
        .iter()
        .map(|q| rank_corpus_for_query(q, &fp32_corpus.embeddings))
        .collect();

    let baseline_self_recall = evaluate_variant_retrieval(
        EvalVariant::Fp32,
        queries,
        &fp32_rankings,
        &fp32_rankings,
        k,
    )
    .recall_at_k;

    let target_variants: Vec<EvalVariant> = match selected_variant {
        Some(v) => vec![v],
        None => EvalVariant::QUANTIZED.to_vec(),
    };

    let mut variant_reports = Vec::with_capacity(target_variants.len());
    for variant in target_variants {
        let variant_rankings = if variant == EvalVariant::Fp32 {
            fp32_rankings.clone()
        } else {
            let (var_corpus, var_queries) = model.embed_pair(corpus, queries, variant, config)?;
            var_queries
                .embeddings
                .iter()
                .map(|q| rank_corpus_for_query(q, &var_corpus.embeddings))
                .collect()
        };

        variant_reports.push(evaluate_variant_retrieval(
            variant,
            queries,
            &fp32_rankings,
            &variant_rankings,
            k,
        ));
    }

    let mut failing_variants = Vec::new();
    if let Some(threshold) = min_recall {
        for report in &variant_reports {
            if report.recall_at_k < threshold {
                failing_variants.push(report.variant);
            }
        }
    }
    let passed = failing_variants.is_empty();

    Ok(RetrievalEvalReport {
        evaluation_mode: EVALUATION_MODE.to_string(),
        model_dir: model_dir.display().to_string(),
        corpus_size: corpus.len(),
        query_count: queries.len(),
        k,
        metric_label,
        pooling: config.pooling,
        baseline_variant: EvalVariant::Fp32,
        baseline_self_recall,
        variants: variant_reports,
        min_recall,
        passed,
        failing_variants,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{cosine_similarity, max_abs_diff};
    use crate::safetensors::write_safetensors;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn ranked(indices: &[usize]) -> Vec<RankedDoc> {
        indices
            .iter()
            .enumerate()
            .map(|(rank, &corpus_index)| RankedDoc {
                corpus_index,
                score: 1.0 / (rank + 1) as f64,
            })
            .collect()
    }

    #[test]
    fn rank_metrics_reward_fp32_order_and_respect_cutoff() {
        let reference = ranked(&[0, 1, 2, 3, 4, 5]);
        let query = [String::from("query")];
        let evaluate = |candidate: Vec<RankedDoc>| {
            evaluate_variant_retrieval(
                EvalVariant::Fp16,
                &query,
                std::slice::from_ref(&reference),
                &[candidate],
                3,
            )
        };
        // Reference gains: 3, 2, 1. Ideal DCG = 3 + 2/log2(3) + 1/2.
        let ideal = 3.0 + 2.0 / 3.0_f64.log2() + 0.5;
        let self_report = evaluate(reference.clone());
        assert_eq!(self_report.recall_at_k, 1.0);
        assert_eq!(self_report.mrr_at_k, 1.0);
        assert_eq!(self_report.ndcg_at_k, 1.0);

        let reversed = evaluate(ranked(&[2, 1, 0, 3, 4, 5]));
        let reversed_ndcg = (1.0 + 2.0 / 3.0_f64.log2() + 1.5) / ideal;
        assert_eq!(reversed.recall_at_k, 1.0);
        assert!((reversed.mrr_at_k - 1.0 / 3.0).abs() < 1e-12);
        assert!((reversed.ndcg_at_k - reversed_ndcg).abs() < 1e-12);
        assert!((reversed.ndcg_at_k - 0.7899980042460358).abs() < 1e-12);
        assert!(reversed.ndcg_at_k < 1.0);
        assert_eq!(reversed.worst_queries[0].mrr_at_k, reversed.mrr_at_k);
        assert_eq!(reversed.worst_queries[0].ndcg_at_k, reversed.ndcg_at_k);

        let partial = evaluate(ranked(&[4, 0, 1, 2, 3, 5]));
        let partial_ndcg = (3.0 / 3.0_f64.log2() + 1.0) / ideal;
        assert!((partial.recall_at_k - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(partial.mrr_at_k, 0.5);
        assert!((partial.ndcg_at_k - partial_ndcg).abs() < 1e-12);

        // The reference's best document is ranked fourth: outside k, MRR is zero.
        let disjoint = evaluate(ranked(&[3, 4, 5, 0, 1, 2]));
        assert_eq!(disjoint.recall_at_k, 0.0);
        assert_eq!(disjoint.mrr_at_k, 0.0);
        assert_eq!(disjoint.ndcg_at_k, 0.0);
    }

    #[test]
    fn rank_metrics_average_all_queries_before_worst_query_truncation() {
        let queries = (0..7).map(|i| format!("query {i}")).collect::<Vec<_>>();
        let reference = vec![ranked(&[0, 1, 2]); 7];
        let mut variant = reference.clone();
        variant[6] = ranked(&[2, 1, 0]);
        let report =
            evaluate_variant_retrieval(EvalVariant::Int8Tensor, &queries, &reference, &variant, 3);
        assert_eq!(report.worst_queries.len(), WORST_QUERIES_LIMIT);
        assert_eq!(report.worst_queries[0].query_index, 6);
        assert_eq!(report.recall_at_k, 1.0);
        assert!((report.mrr_at_k - (6.0 + 1.0 / 3.0) / 7.0).abs() < 1e-12);
        assert!((report.ndcg_at_k - (6.0 + 0.7899980042460358) / 7.0).abs() < 1e-12);
    }

    #[test]
    fn rank_metrics_handle_empty_cutoff_single_document_and_tied_scores() {
        let empty = ranked(&[]);
        let one = ranked(&[0]);
        assert_eq!(ranking_metrics(&empty, &empty), (0.0, 0.0));
        assert_eq!(ranking_metrics(&one, &empty), (0.0, 0.0));
        assert_eq!(ranking_metrics(&empty, &one), (0.0, 0.0));
        assert_eq!(ranking_metrics(&one, &one), (1.0, 1.0));
        assert_eq!(ranking_metrics(&one, &ranked(&[1])), (0.0, 0.0));
        let reference = rank_corpus_for_query(&[1.0, 0.0], &[vec![1.0, 0.0], vec![1.0, 0.0]]);
        assert_eq!(
            reference
                .iter()
                .map(|doc| doc.corpus_index)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(ranking_metrics(&reference, &reference), (1.0, 1.0));
        let queries = [String::from("query")];
        let zero = evaluate_variant_retrieval(
            EvalVariant::Fp32,
            &queries,
            std::slice::from_ref(&reference),
            std::slice::from_ref(&reference),
            0,
        );
        assert_eq!(
            (zero.recall_at_k, zero.mrr_at_k, zero.ndcg_at_k),
            (0.0, 0.0, 0.0)
        );
        let no_queries = evaluate_variant_retrieval(EvalVariant::Fp32, &[], &[], &[], 3);
        assert_eq!(
            (
                no_queries.recall_at_k,
                no_queries.mrr_at_k,
                no_queries.ndcg_at_k
            ),
            (0.0, 0.0, 0.0)
        );
        assert!(no_queries.worst_queries.is_empty());
    }

    #[test]
    fn rank_metrics_legacy_json_defaults_to_zero() {
        let report: VariantRetrievalReport = serde_json::from_value(serde_json::json!({
            "variant": "fp16",
            "recall_at_k": 0.5,
            "mean_rank_displacement": 1.0,
            "worst_queries": [{
                "query_index": 0, "query": "legacy", "recall_at_k": 0.5,
                "mean_rank_displacement": 1.0, "fp32_top_k": [], "variant_top_k": []
            }]
        }))
        .unwrap();
        assert_eq!(report.recall_at_k, 0.5);
        assert_eq!(report.mrr_at_k, 0.0);
        assert_eq!(report.ndcg_at_k, 0.0);
        assert_eq!(report.worst_queries[0].recall_at_k, 0.5);
        assert_eq!(report.worst_queries[0].mrr_at_k, 0.0);
        assert_eq!(report.worst_queries[0].ndcg_at_k, 0.0);
    }

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    thread_local! {
        // Per thread, so tests running in parallel do not see each other's builds.
        static MODEL_BUILDS: std::cell::RefCell<Vec<EvalVariant>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    pub(super) fn record_model_build(variant: EvalVariant) {
        MODEL_BUILDS.with(|builds| builds.borrow_mut().push(variant));
    }

    fn take_model_builds() -> Vec<EvalVariant> {
        MODEL_BUILDS.with(|builds| builds.take())
    }

    fn temp_fixture_dir(label: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "crushml-eval-test-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = ((self.0 >> 33) as u32) as f32 / (u32::MAX as f32);
            // Spread values in [-1.5, 1.5] so quantization variants differ measurably.
            (bits * 2.0 - 1.0) * 1.5
        }
    }

    fn build_synthetic_bert_tensors() -> Vec<TensorData> {
        let vocab = 16usize;
        let hidden = 8usize;
        let max_pos = 32usize;
        let type_vocab = 2usize;
        let inter = 16usize;
        let mut rng = Lcg::new(0x5EED_B3A7);

        let mut make = |name: &str, shape: Vec<usize>, ones: bool| {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = if ones {
                vec![1.0; n]
            } else {
                (0..n).map(|_| rng.next_f32()).collect()
            };
            TensorData::from_f32(name, shape, &vals)
        };

        vec![
            make(
                "embeddings.word_embeddings.weight",
                vec![vocab, hidden],
                false,
            ),
            make(
                "embeddings.position_embeddings.weight",
                vec![max_pos, hidden],
                false,
            ),
            make(
                "embeddings.token_type_embeddings.weight",
                vec![type_vocab, hidden],
                false,
            ),
            make("embeddings.LayerNorm.weight", vec![hidden], true),
            make("embeddings.LayerNorm.bias", vec![hidden], false),
            make(
                "encoder.layer.0.attention.self.query.weight",
                vec![hidden, hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.query.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.key.weight",
                vec![hidden, hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.key.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.value.weight",
                vec![hidden, hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.value.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.output.dense.weight",
                vec![hidden, hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.output.dense.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.output.LayerNorm.weight",
                vec![hidden],
                true,
            ),
            make(
                "encoder.layer.0.attention.output.LayerNorm.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.intermediate.dense.weight",
                vec![inter, hidden],
                false,
            ),
            make(
                "encoder.layer.0.intermediate.dense.bias",
                vec![inter],
                false,
            ),
            make(
                "encoder.layer.0.output.dense.weight",
                vec![hidden, inter],
                false,
            ),
            make("encoder.layer.0.output.dense.bias", vec![hidden], false),
            make(
                "encoder.layer.0.output.LayerNorm.weight",
                vec![hidden],
                true,
            ),
            make("encoder.layer.0.output.LayerNorm.bias", vec![hidden], false),
        ]
    }

    fn write_synthetic_config_and_tokenizer(dir: &Path) {
        let config_json = r#"{
  "vocab_size": 16,
  "hidden_size": 8,
  "num_hidden_layers": 1,
  "num_attention_heads": 2,
  "intermediate_size": 16,
  "hidden_act": "gelu",
  "hidden_dropout_prob": 0.0,
  "max_position_embeddings": 32,
  "type_vocab_size": 2,
  "initializer_range": 0.02,
  "layer_norm_eps": 1e-12,
  "pad_token_id": 0,
  "position_embedding_type": "absolute",
  "use_cache": false,
  "model_type": "bert"
}"#;
        std::fs::write(dir.join("config.json"), config_json).expect("write config.json");

        let tokenizer_json = r###"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {
    "type": "BertNormalizer",
    "clean_text": true,
    "handle_chinese_chars": true,
    "strip_accents": true,
    "lowercase": true
  },
  "pre_tokenizer": {
    "type": "Whitespace"
  },
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [
      {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}},
      {"SpecialToken": {"id": "[SEP]", "type_id": 0}}
    ],
    "pair": [
      {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}},
      {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
      {"Sequence": {"id": "B", "type_id": 1}},
      {"SpecialToken": {"id": "[SEP]", "type_id": 1}}
    ],
    "special_tokens": {
      "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
      "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]}
    }
  },
  "decoder": null,
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0,
      "[UNK]": 1,
      "[CLS]": 2,
      "[SEP]": 3,
      "hello": 4,
      "world": 5,
      "rust": 6,
      "quantization": 7,
      "embedding": 8,
      "search": 9,
      "model": 10,
      "fast": 11,
      "bert": 12,
      "weight": 13,
      "cosine": 14,
      "eval": 15
    }
  }
}"###;
        std::fs::write(dir.join("tokenizer.json"), tokenizer_json).expect("write tokenizer.json");
    }

    fn create_single_file_fixture(label: &str) -> PathBuf {
        let dir = temp_fixture_dir(label);
        write_synthetic_config_and_tokenizer(&dir);
        let tensors = build_synthetic_bert_tensors();
        write_safetensors(&dir.join("model.safetensors"), &tensors, None)
            .expect("write model.safetensors");
        dir
    }

    fn create_sharded_fixture(label: &str) -> PathBuf {
        let dir = temp_fixture_dir(label);
        write_synthetic_config_and_tokenizer(&dir);
        let tensors = build_synthetic_bert_tensors();
        let mid = tensors.len() / 2;
        let shard1 = "model-00001-of-00002.safetensors";
        let shard2 = "model-00002-of-00002.safetensors";
        write_safetensors(&dir.join(shard1), &tensors[..mid], None).expect("write shard 1");
        write_safetensors(&dir.join(shard2), &tensors[mid..], None).expect("write shard 2");

        let mut weight_map = BTreeMap::new();
        for t in &tensors[..mid] {
            weight_map.insert(t.name.clone(), shard1.to_string());
        }
        for t in &tensors[mid..] {
            weight_map.insert(t.name.clone(), shard2.to_string());
        }
        let index_json = serde_json::json!({ "weight_map": weight_map });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json).expect("serialize index"),
        )
        .expect("write index.json");
        dir
    }

    #[test]
    fn masked_mean_pool_ignores_padded_positions() {
        let device = Device::Cpu;
        // Batch of 2, seq_len 3, hidden_size 2.
        // Row 0 has 2 active tokens ([1, 3] and [3, 5]) plus a huge padded token [100, -100].
        // Row 1 has 1 active token ([4, 6]) plus 2 padded tokens.
        let hidden = Tensor::from_vec(
            vec![
                1.0_f32, 3.0, 3.0, 5.0, 100.0, -100.0, // row 0
                4.0, 6.0, 999.0, 999.0, -50.0, 50.0, // row 1
            ],
            (2, 3, 2),
            &device,
        )
        .unwrap();
        let mask = Tensor::from_vec(vec![1u32, 1, 0, 1, 0, 0], (2, 3), &device).unwrap();

        let pooled = masked_mean_pool(&hidden, &mask)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!((pooled[0][0] - 2.0).abs() < 1e-6);
        assert!((pooled[0][1] - 4.0).abs() < 1e-6);
        assert!((pooled[1][0] - 4.0).abs() < 1e-6);
        assert!((pooled[1][1] - 6.0).abs() < 1e-6);
    }

    #[test]
    fn cls_pool_extracts_first_token() {
        let device = Device::Cpu;
        let hidden = Tensor::from_vec(
            vec![1.5_f32, -2.5, 10.0, 20.0, 3.0, 4.0, 5.0, 6.0],
            (2, 2, 2),
            &device,
        )
        .unwrap();
        let pooled = cls_pool(&hidden).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(pooled[0], vec![1.5, -2.5]);
        assert_eq!(pooled[1], vec![3.0, 4.0]);
    }

    #[test]
    fn l2_normalize_rows_produces_unit_norm_and_handles_zero_row() {
        let device = Device::Cpu;
        let emb = Tensor::from_vec(vec![3.0_f32, 4.0, 0.0, 0.0], (2, 2), &device).unwrap();
        let norm = l2_normalize_rows(&emb).unwrap().to_vec2::<f32>().unwrap();
        assert!((norm[0][0] - 0.6).abs() < 1e-6);
        assert!((norm[0][1] - 0.8).abs() < 1e-6);
        assert!(norm[1].iter().all(|v| v.is_finite() && *v == 0.0));
    }

    #[test]
    fn synthetic_bert_embeds_all_variants_and_swaps_dequantized_tensors() {
        let dir = create_single_file_fixture("single");
        let model = BertEmbeddingModel::from_dir(&dir).expect("load synthetic BERT");
        assert_eq!(model.config().hidden_size, 8);
        assert_eq!(model.tensor_count(), 21);

        let texts = ["hello world", "fast rust quantization embedding search"];
        let cfg = EvalConfig::default();

        // Verify variant tensor swapping directly on weight tensors.
        let fp32_tensors = model
            .build_variant_tensors(EvalVariant::Fp32, cfg.int4_block_size)
            .unwrap();
        let fp16_tensors = model
            .build_variant_tensors(EvalVariant::Fp16, cfg.int4_block_size)
            .unwrap();
        let int4_tensors = model
            .build_variant_tensors(EvalVariant::Int4Packed, cfg.int4_block_size)
            .unwrap();

        let w_name = "encoder.layer.0.intermediate.dense.weight";
        let w_fp32 = fp32_tensors[w_name]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let w_fp16 = fp16_tensors[w_name]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let w_int4 = int4_tensors[w_name]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(w_fp32.len(), w_fp16.len());
        assert_eq!(w_fp32.len(), w_int4.len());
        let diff_fp16 = max_abs_diff(&w_fp32, &w_fp16);
        let diff_int4 = max_abs_diff(&w_fp32, &w_int4);
        assert!(
            diff_fp16 > 0.0,
            "FP16 dequantization should introduce tiny rounding drift"
        );
        assert!(
            diff_int4 > diff_fp16,
            "INT4 dequantization drift ({diff_int4}) should exceed FP16 drift ({diff_fp16})"
        );

        // Run all 5 variants end-to-end.
        let batches = model.embed_all_variants(&texts, &cfg).unwrap();
        assert_eq!(batches.len(), 5);

        for batch in &batches {
            assert_eq!(batch.evaluation_mode, EVALUATION_MODE);
            assert_eq!(batch.evaluation_mode, "dequantized_f32_weights");
            assert_eq!(batch.pooling, PoolingStrategy::Mean);
            assert!(batch.normalized);
            assert_eq!(batch.dim, 8);
            assert_eq!(batch.embeddings.len(), 2);
            for row in &batch.embeddings {
                assert_eq!(row.len(), 8);
                assert!(row.iter().all(|v| v.is_finite()));
                let l2 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                assert!((l2 - 1.0).abs() < 1e-5, "expected unit L2 norm, got {l2}");
            }
        }

        // Determinism check: running FP32 twice produces identical vectors.
        let repeat = model.embed(&texts, EvalVariant::Fp32, &cfg).unwrap();
        assert_eq!(batches[0].embeddings, repeat.embeddings);

        // Variant swapping actually affects output embeddings (INT4 differs from FP32).
        let fp32_emb = &batches[0].embeddings[0];
        let int4_emb = &batches[4].embeddings[0];
        assert!(
            max_abs_diff(fp32_emb, int4_emb) > 1e-4,
            "INT4 embeddings should differ measurably from FP32 baseline"
        );
        assert!(
            cosine_similarity(fp32_emb, &batches[1].embeddings[0]) > 0.999,
            "FP16 embeddings should closely match FP32 baseline"
        );

        // Verify CLS pooling produces distinct embeddings from mean pooling.
        let cls_cfg = EvalConfig {
            pooling: PoolingStrategy::Cls,
            ..EvalConfig::default()
        };
        let cls_batch = model.embed(&texts, EvalVariant::Fp32, &cls_cfg).unwrap();
        assert_eq!(cls_batch.pooling, PoolingStrategy::Cls);
        assert_eq!(cls_batch.evaluation_mode, EVALUATION_MODE);
        assert!(max_abs_diff(&batches[0].embeddings[0], &cls_batch.embeddings[0]) > 1e-4);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sharded_checkpoint_matches_single_file_embeddings() {
        let single_dir = create_single_file_fixture("cmp-single");
        let sharded_dir = create_sharded_fixture("cmp-sharded");

        let single_model = BertEmbeddingModel::from_dir(&single_dir).unwrap();
        let sharded_model = BertEmbeddingModel::from_dir(&sharded_dir).unwrap();

        let texts = ["bert model eval", "hello rust"];
        let cfg = EvalConfig::default();

        let single_out = single_model
            .embed(&texts, EvalVariant::Int8Channel, &cfg)
            .unwrap();
        let sharded_out = sharded_model
            .embed(&texts, EvalVariant::Int8Channel, &cfg)
            .unwrap();

        assert_eq!(single_out.evaluation_mode, EVALUATION_MODE);
        assert_eq!(sharded_out.evaluation_mode, EVALUATION_MODE);
        for (a, b) in single_out
            .embeddings
            .iter()
            .zip(sharded_out.embeddings.iter())
        {
            assert!(max_abs_diff(a, b) < 1e-6);
        }

        let _ = std::fs::remove_dir_all(&single_dir);
        let _ = std::fs::remove_dir_all(&sharded_dir);
    }

    #[test]
    fn errors_cleanly_on_missing_files_or_invalid_block_size() {
        let missing = temp_fixture_dir("missing");
        assert!(BertEmbeddingModel::from_dir(&missing).is_err());
        let _ = std::fs::remove_dir_all(&missing);

        let dir = create_single_file_fixture("bad-block");
        let model = BertEmbeddingModel::from_dir(&dir).unwrap();
        let bad_cfg = EvalConfig {
            int4_block_size: 12, // not a power of two
            ..EvalConfig::default()
        };
        assert!(model
            .embed(&["hello"], EvalVariant::Int4Packed, &bad_cfg)
            .is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn evaluate_retrieval_builds_each_variant_model_once() {
        let dir = create_single_file_fixture("build-once");
        let corpus = ["hello world", "rust quantization", "fast bert model"].map(String::from);
        let queries = ["rust", "bert model"].map(String::from);
        let cfg = EvalConfig::default();

        take_model_builds();
        evaluate_retrieval(&dir, &corpus, &queries, None, &cfg, None).unwrap();
        assert_eq!(take_model_builds(), EvalVariant::ALL.to_vec());

        evaluate_retrieval(&dir, &corpus, &queries, Some(EvalVariant::Fp32), &cfg, None).unwrap();
        assert_eq!(take_model_builds(), vec![EvalVariant::Fp32]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn embed_pair_is_bit_identical_to_two_embed_calls() {
        let dir = create_single_file_fixture("pair");
        let model = BertEmbeddingModel::from_dir(&dir).unwrap();
        let corpus = [
            "hello world",
            "fast rust quantization embedding search",
            "bert",
        ]
        .map(String::from);
        let queries = ["cosine eval", "model"].map(String::from);
        let bits = |batch: &EmbeddingBatch| -> Vec<Vec<u32>> {
            batch
                .embeddings
                .iter()
                .map(|row| row.iter().map(|v| v.to_bits()).collect())
                .collect()
        };

        for pooling in [PoolingStrategy::Mean, PoolingStrategy::Cls] {
            for batch_size in [None, Some(2)] {
                for variant in EvalVariant::ALL {
                    let cfg = EvalConfig {
                        pooling,
                        batch_size,
                        ..EvalConfig::default()
                    };
                    let (pair_corpus, pair_queries) =
                        model.embed_pair(&corpus, &queries, variant, &cfg).unwrap();
                    let corpus_alone = model.embed(&corpus, variant, &cfg).unwrap();
                    let queries_alone = model.embed(&queries, variant, &cfg).unwrap();
                    assert_eq!(bits(&pair_corpus), bits(&corpus_alone));
                    assert_eq!(bits(&pair_queries), bits(&queries_alone));
                }
            }
        }

        // Bad settings fail with the same message on both paths.
        let defaults = EvalConfig::default;
        for cfg in [
            EvalConfig {
                int4_block_size: 12,
                ..defaults()
            },
            EvalConfig {
                batch_size: Some(0),
                ..defaults()
            },
            EvalConfig {
                max_length: Some(0),
                ..defaults()
            },
        ] {
            let pair = model.embed_pair(&corpus, &queries, EvalVariant::Int4Packed, &cfg);
            let single = model.embed(&corpus, EvalVariant::Int4Packed, &cfg);
            assert_eq!(pair.unwrap_err(), single.unwrap_err());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The synthetic BERT with three encoder layers, a pooler and an `I64` buffer.
    fn create_multi_layer_fixture(label: &str) -> PathBuf {
        let dir = create_single_file_fixture(label);
        let mut tensors = build_synthetic_bert_tensors();
        let first_layer: Vec<TensorData> = tensors
            .iter()
            .filter(|t| t.name.starts_with("encoder.layer.0."))
            .cloned()
            .collect();
        for layer in 1..3 {
            let prefix = format!("encoder.layer.{layer}.");
            tensors.extend(first_layer.iter().map(|t| TensorData {
                name: t.name.replace("encoder.layer.0.", &prefix),
                ..t.clone()
            }));
        }
        let pooler: Vec<f32> = (0..64).map(|i| (i as f32 * 0.7).sin()).collect();
        tensors.push(TensorData::from_f32(
            "pooler.dense.weight",
            vec![8, 8],
            &pooler,
        ));
        tensors.push(TensorData {
            name: "embeddings.position_ids".to_string(),
            dtype: DType::I64,
            shape: vec![1, 2],
            raw: [0i64, 1].iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
        write_safetensors(&dir.join("model.safetensors"), &tensors, None).unwrap();
        dir
    }

    fn share_sum(drifts: &[ComponentDrift], share: fn(&ComponentDrift) -> f64) -> f64 {
        drifts.iter().map(share).sum()
    }

    #[test]
    fn layer_drift_finds_the_corrupted_layer() {
        let dir = create_multi_layer_fixture("drift-corrupt");
        let model = BertEmbeddingModel::from_dir(&dir).unwrap();
        let baseline = model.build_variant_tensors(EvalVariant::Fp32, 32).unwrap();

        for corrupted in 0..3 {
            // Small rounding errors everywhere, and a clear error in one layer.
            let mut weights = model.build_variant_tensors(EvalVariant::Fp16, 32).unwrap();
            let name = format!("encoder.layer.{corrupted}.output.dense.weight");
            let broken = (&weights[&name] * -1.0).unwrap();
            weights.insert(name, broken);

            let report = attribute_layer_drift(&baseline, &weights).unwrap();
            assert_eq!(report.layers.len(), 5);
            let worst = &report.layers[0];
            assert_eq!(worst.component, format!("encoder.layer.{corrupted}"));
            assert!(worst.squared_error_share > 0.99);
            assert!(worst.cosine_error_share > 0.99);
            assert!(worst.cosine_similarity < report.layers[1].cosine_similarity);
            assert!(worst.rmse > 100.0 * report.layers[1].rmse);
            assert_eq!(report.groups[0].component, "encoder");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn layer_drift_adds_up_to_the_whole_model() {
        let dir = create_multi_layer_fixture("drift-sum");
        let model = BertEmbeddingModel::from_dir(&dir).unwrap();
        let cfg = EvalConfig::default();
        let baseline = model.build_variant_tensors(EvalVariant::Fp32, 32).unwrap();

        for variant in EvalVariant::QUANTIZED {
            let report = model.layer_drift(variant, &cfg).unwrap();
            assert_eq!(report.evaluation_mode, "dequantized_f32_weights");

            // The overall numbers, computed directly from all weights in one vector.
            let candidate = model.build_variant_tensors(variant, 32).unwrap();
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for (name, tensor) in &baseline {
                if tensor.dtype() == CandleDType::F32 {
                    a.extend(tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap());
                    b.extend(
                        candidate[name]
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap(),
                    );
                }
            }
            let error_sq: f64 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                .sum();
            assert!((report.rmse - (error_sq / a.len() as f64).sqrt()).abs() < 1e-12);
            assert!((report.cosine_similarity - cosine_similarity_f32(&a, &b)).abs() < 1e-12);

            for drifts in [&report.layers, &report.groups] {
                assert_eq!(drifts.iter().map(|d| d.numel).sum::<usize>(), a.len());
                assert!((share_sum(drifts, |d| d.squared_error_share) - 1.0).abs() < 1e-9);
                assert!((share_sum(drifts, |d| d.cosine_error_share) - 1.0).abs() < 1e-9);
            }
            let mut groups: Vec<&str> = report.groups.iter().map(|g| &*g.component).collect();
            groups.sort_unstable();
            assert_eq!(groups, ["embeddings", "encoder", "pooler"]);
        }

        // Nothing changed: no error, and no shares either.
        let same = model.layer_drift(EvalVariant::Fp32, &cfg).unwrap();
        assert_eq!((same.cosine_similarity, same.rmse), (1.0, 0.0));
        assert_eq!(share_sum(&same.layers, |d| d.squared_error_share), 0.0);
        assert_eq!(share_sum(&same.layers, |d| d.cosine_error_share), 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn layer_drift_groups_tensor_names() {
        for (name, component) in [
            ("embeddings.word_embeddings.weight", "embeddings"),
            ("bert.embeddings.LayerNorm.bias", "embeddings"),
            (
                "encoder.layer.11.attention.self.key.weight",
                "encoder.layer.11",
            ),
            (
                "bert.encoder.layer.2.output.dense.weight",
                "encoder.layer.2",
            ),
            ("pooler.dense.weight", "pooler"),
            ("cls.predictions.bias", "other"),
        ] {
            assert_eq!(bert_component(name), component, "{name}");
        }
    }

    #[test]
    fn layer_drift_rejects_weights_that_do_not_match() {
        let map = |name: &str, values: &[f32]| {
            let tensor = Tensor::from_vec(values.to_vec(), values.len(), &Device::Cpu).unwrap();
            HashMap::from([(name.to_string(), tensor)])
        };
        let base = map("pooler.dense.bias", &[1.0, 2.0]);
        for (candidate, message) in [
            (HashMap::new(), "missing in the candidate"),
            (map("pooler.dense.bias", &[1.0]), "differs in shape or type"),
            (
                map("pooler.dense.bias", &[1.0, f32::NAN]),
                "contains NaN or infinite values",
            ),
        ] {
            let err = attribute_layer_drift(&base, &candidate).unwrap_err();
            assert!(err.contains("'pooler.dense.bias'"), "{err}");
            assert!(err.contains(message), "{err}");
        }
        let err = attribute_layer_drift(&HashMap::new(), &base).unwrap_err();
        assert!(err.contains("missing in the baseline"), "{err}");
    }
}
