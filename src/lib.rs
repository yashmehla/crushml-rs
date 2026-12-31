//! # crushml
//!
//! Fast, pure-Rust ML model quantizer, `.safetensors` compressor, and edge/browser bundler.
//!
//! Sweeps `FP32`, `FP16`, `INT8` (per-tensor & per-channel), and packed `INT4` quantization
//! using `rayon`, measures reconstruction error, cosine similarity, and CPU inference latency,
//! and emits ready-to-use Rust and TypeScript (`onnxruntime-web`) snippets plus an optional
//! local Pareto Frontier studio UI.

pub mod codegen;
pub mod engine;
pub mod gguf_reader;
pub mod quantize;
pub mod safetensors;
pub mod server;

pub use engine::{run_crush, CrushConfig, CrushResult, VariantReport};
