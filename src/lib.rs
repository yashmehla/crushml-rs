//! # crushml
//!
//! Fast, pure-Rust ML model quantizer, `.safetensors` compressor, and edge/browser bundler.
//!
//! Sweeps `FP32`, `FP16`, `INT8` (per-tensor & per-channel), and packed `INT4` quantization
//! using `rayon`, measures reconstruction error, cosine similarity, and CPU inference latency,
//! and emits ready-to-use Rust and TypeScript (`onnxruntime-web`) snippets plus an optional
//! local Pareto Frontier studio UI.
//!
//! Start with [`safetensors`] to prepare model weights and [`quantize`] to measure
//! how closely the compressed values reproduce them.

mod atomic_file;
pub mod codegen;
pub mod dequant;
pub mod diff;
pub mod engine;
#[cfg(feature = "eval")]
pub mod eval;
pub mod gguf_reader;
pub mod onnx;
pub mod quantize;
pub mod safetensors;
pub mod server;
pub mod sha256;

pub mod gguf;
pub mod gguf_quant;
pub mod hf;

pub use engine::{
    allocate_mixed_precision_budget, run_crush, run_crush_mmap, AllocPrecision, CrushConfig,
    CrushResult, MixedPrecisionPlan, TensorAllocation, TensorBudgetProfile, VariantReport,
};
