# Changelog

## [Unreleased]

### Added
- Read `F8_E4M3` and `F8_E5M2` tensors from `.safetensors` files and decode them to `f32`. The quantization sweep copies them through unchanged.
- `crushml diff` compares two `.onnx` models initializer by initializer. Weights written by `crushml run` are matched with the originals by name and compared by their decoded values.
- `crushml run` and `crushml diff` include `.onnx` weights in `Constant` nodes and in the subgraphs of `If`, `Loop` and `Scan`.
- `crushml::eval::attribute_layer_drift` and `BertEmbeddingModel::layer_drift` (`--features eval`) show which encoder layer, or the embeddings or pooler, has the largest weight error.
- `results.json` and `--json` record the SHA-256 digest of every variant that `crushml run` writes, in `sha256`.

### Changed
- Models, `infer.*`, `results.json` and `report.md` are written under a temporary name and moved into place once they are complete, so an interrupted or failed run leaves no truncated artifact. Existing files are still never overwritten.

## [0.1.1] - 2026-12-30

### Fixed & Improved
- Support and preserve non-float `.safetensors` dtypes (`I64`, `I32`, `I16`, `U64`, `U32`, `U16`, `BOOL`, `F64`) such as Hugging Face `embeddings.position_ids`.
- Parallelize `INT8` and packed `INT4` quantization passes with `rayon` and measure real parallel dequantization latency (`p50`/`p95`).
- Verified against `sentence-transformers/all-MiniLM-L6-v2` (22.7M params, 86.7 MB -> 13.6 MB packed INT4).

## [0.1.0] - 2026-12-30

### Added
- Zero-dependency `.safetensors` binary parser and writer (`F32`, `F16`, `BF16`, `I8`, `U8`).
- Multi-threaded quantization sweep (`FP32`, `FP16`, `INT8` per-tensor & per-channel, packed `INT4`).
- CLI (`crushml run`, `crushml ui`, `--demo`, `--json`) and Rust library API (`crushml::run_crush`).
- Embedded HTTP studio UI (`tiny_http`) with log10 Pareto Frontier SVG chart and generated `infer.rs` / `infer.ts` snippets.
