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
    quantize_int4_packed, quantize_int8_symmetric,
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
    pub max_length: Option<usize>,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            pooling: PoolingStrategy::Mean,
            normalize: true,
            int4_block_size: INT4_BLOCK_SIZE,
            max_length: None,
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

    /// Generate embeddings for `texts` using `variant` weights.
    pub fn embed<S: AsRef<str>>(
        &self,
        texts: &[S],
        variant: EvalVariant,
        eval_cfg: &EvalConfig,
    ) -> Result<EmbeddingBatch, String> {
        validate_int4_block_size(eval_cfg.int4_block_size)?;

        if texts.is_empty() {
            return Ok(EmbeddingBatch {
                evaluation_mode: EVALUATION_MODE.to_string(),
                variant,
                pooling: eval_cfg.pooling,
                normalized: eval_cfg.normalize,
                dim: self.config.hidden_size,
                embeddings: Vec::new(),
            });
        }

        let tensors = self.build_variant_tensors(variant, eval_cfg.int4_block_size)?;
        let vb = VarBuilder::from_tensors(tensors, CandleDType::F32, &self.device);
        let model = BertModel::load(vb, &self.config).map_err(|e| {
            format!(
                "Failed to construct BertModel for {}: {e}",
                variant.as_str()
            )
        })?;

        let (input_ids, token_type_ids, attention_mask) =
            self.encode_batch(texts, eval_cfg.max_length)?;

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

        let embeddings = final_tensor
            .to_vec2::<f32>()
            .map_err(|e| format!("Failed to extract embedding vectors: {e}"))?;

        Ok(EmbeddingBatch {
            evaluation_mode: EVALUATION_MODE.to_string(),
            variant,
            pooling: eval_cfg.pooling,
            normalized: eval_cfg.normalize,
            dim: self.config.hidden_size,
            embeddings,
        })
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
            let q = quantize_int4_packed(weights, int4_block_size);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{cosine_similarity, max_abs_diff};
    use crate::safetensors::write_safetensors;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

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
}
