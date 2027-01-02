<div align="center">

# crushml (Rust)

**Blazing-fast, zero-Python ML model quantizer, `.safetensors` compressor & starter inference snippet generator.**  
Sweep `FP32` → `FP16` → `INT8` (per-tensor & per-channel) → packed `INT4` in parallel with `rayon`, inspect cosine fidelity & dequantization latency, generate starter `infer.rs` / `infer.ts` (expecting a separately exported ONNX model) / `infer.py` loaders, and launch a single-binary local studio.

[![CI](https://github.com/yashmehla/crushml-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/yashmehla/crushml-rs/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/crushml.svg)](https://crates.io/crates/crushml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Good First Issues](https://img.shields.io/github/issues/yashmehla/crushml-rs/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/yashmehla/crushml-rs/labels/good%20first%20issue)
[![SWoC27](https://img.shields.io/github/issues/yashmehla/crushml-rs/SWoC27?label=SWoC27&color=9f1239)](https://github.com/yashmehla/crushml-rs/labels/SWoC27)
[![Discord](https://img.shields.io/badge/Discord-Join%20Community-5865F2?logo=discord&logoColor=white)](https://discord.com/invite/ktxS69BRRW)

</div>

<p align="center">
  <img src="https://raw.githubusercontent.com/yashmehla/crushml-rs/main/docs/studio.jpg" alt="crushml-rs Quantization Studio" width="100%" />
</p>

> [!TIP]
> **New to Open Source or `SWoC27`?** Check out [#51 (First-Time Onboarding - No Code Needed)](https://github.com/yashmehla/crushml-rs/issues/51): run `crushml run --demo --ui` locally and open a PR (`Ref #51`) with two screenshots and `contributors/<your-github-username>.md` to earn your first `SWoC27` (`Easy`) contribution, or jump straight into any open issue below.

---

## Why `crushml` in Rust?

- **Zero Python / C++ Runtime Bloat:** Compiles to a single ~2–4 MB native binary with an embedded `.safetensors` parser/writer, quantization engine, and HTTP studio UI.
- **5 Precisions in One Sweep:** Evaluates `FP32`, IEEE 754 `FP16`, symmetric `INT8` (per-tensor & per-channel), and **packed 4-bit `INT4`** (2 weights per byte, up to ~8× theoretical weight compression; **6.39×** measured end-to-end on `all-MiniLM-L6-v2`).
- **Parallel Execution (`rayon`):** Decodes and quantizes tensor graphs across all CPU cores with reconstruction cosine similarity, max absolute error, prediction flips, and `p50`/`p95` dequantization latency.
- **Library + CLI + Local Studio:** Use it directly as a Rust crate (`crushml::run_crush`) or launch the interactive Pareto Frontier web studio (`--ui`).
- **Companion Python Package:** Looking for PyTorch / ONNX Runtime / scikit-learn support? Check out [`yashmehla/crushml`](https://github.com/yashmehla/crushml).

---

## Installation

```bash
cargo install crushml
```

Or build from source:

```bash
git clone https://github.com/yashmehla/crushml-rs.git
cd crushml-rs
cargo install --path .
```

Or run via Docker:

```bash
docker run --rm -v "$PWD:/data" ghcr.io/yashmehla/crushml-rs:latest run --demo --json
```

---

## Real-World Benchmark (`sentence-transformers/all-MiniLM-L6-v2`)

Tested on [`all-MiniLM-L6-v2/model.safetensors`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (**104 tensors, 22,713,728 parameters**, preserving `I64` `embeddings.position_ids` verbatim; full 5-variant sweep + disk writes completed in ~10.2s):

| Variant | DType | Size (KB) | Saved | Cosine Sim | Dequant p50 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `fp32_baseline` | `F32` | 88,738.63 | 0.0% | 1.000000 | 22.66 |
| `fp16` | `F16` | 44,376.87 | 50.0% | 1.000000 | 93.21 |
| `int8_tensor` | `I8` | 22,207.54 | 75.0% | 0.996826 | 21.95 |
| `int8_channel` | `I8` | 22,411.21 | 74.7% | **0.999962** | 23.06 |
| **`int4_packed`** | `I4_PACKED` | **13,889.26** | **84.3%** | 0.995167 | **12.30** |

> `int4_packed` shrinks `all-MiniLM-L6-v2` **6.39x** (`88.7 MB` -> `13.9 MB`), while `int8_channel` cuts size by **74.7%** at **0.999962** cosine similarity.
>
> **Format note:** `I4_PACKED` is a custom dtype storing two signed 4-bit nibbles per `U8` byte alongside `.scale` tensors (not decoded natively by standard `safetensors` loaders without unpacking). GGUF export (`--format gguf`) currently produces tensor containers without full inference metadata.

---

## Quick Start

```bash
# Run the built-in benchmark & open the Pareto Frontier web studio
crushml run --demo --ui

# Quantize any Hugging Face / Candle / PyTorch .safetensors file
crushml run model.safetensors --ui

# Write one precision straight to one file, without the sweep
crushml quantize model.safetensors --precision int8_channel -o model-int8.safetensors

# Sharded checkpoint: pass its directory or model.safetensors.index.json
crushml run ./my-model/

# Machine-readable JSON output for CI pipelines
crushml run model.safetensors --json

# Header-only checkpoint summary (fast); optional full health preflight
crushml inspect model.safetensors
crushml inspect model.safetensors --strict --json
# Estimate default sweep disk use without reading weight payloads
crushml inspect model.safetensors --estimate --block-size 32 --json

# Compare checkpoints by tensor name
crushml diff baseline.safetensors candidate.safetensors
crushml diff baseline.safetensors candidate.safetensors --json
# Fail a CI job if a tensor falls outside the accepted fidelity limits
crushml diff baseline.safetensors candidate.safetensors --min-cosine 0.99 --max-abs 0.05 --strict

# Display build information and active Rayon worker count
crushml info
crushml info --json

# Re-open a saved run in the local studio
crushml ui .crushml/run-1735550000/results.json
```

`inspect` is header-only by default. Add `--strict` to scan all floating-point
payloads (F64, F32, F16, BF16, F8_E4M3, F8_E5M2) in bounded chunks and check
for empty tensors of any dtype. Both signs of infinity are counted; F8_E4M3
uses finite-only E4M3FN encoding, where only its two NaN patterns are non-finite.
F64 values are checked in their native encoding, not narrowed to F32. Integer
and boolean payloads are not scanned, and scalar tensors are not empty.
A strict report includes aggregate NaN, Inf and empty-tensor counts plus each
offending tensor's name and counts, regardless of `--top` or `--sort`.
With `--json`, the ordinary summary fields are preserved and a `health` object
(`passed`, `nan_count`, `inf_count`, `empty_tensor_count`, `offending_tensors`)
is added. The full report is printed before exit code 1 for an unhealthy
checkpoint. Healthy checkpoints return 0. This works across safetensors shards.

Use `inspect --estimate` for a zero-decode preflight of the default safetensors
sweep (`fp16`, `int8_tensor`, `int8_channel`, `int4_packed`). Only checkpoint
headers and any shard index are read. `--block-size` selects the INT4 block size
(default 32; power of two >= 8) and requires `--estimate`. The estimate lists
exact weight/passthrough payload bytes, generated F32 scale bytes, padded header
bytes (including the 8-byte prefix), and estimated file bytes for each variant,
plus their total. It accounts for odd packed INT4 lengths, scalars, empty tensors,
per-channel scale counts and nonquantized dtypes (including FP8) copied unchanged.
It assumes no `--skip-1d`/`--keep-fp16` overrides and excludes the existing input
baseline and auxiliary run reports. The largest streaming buffer is the maximum
single raw, decoded/reconstructed F32, or declared output tensor buffer (including
scales), **not** peak process memory or a RAM requirement; multiple buffers,
activations, allocator overhead and runtime scratch may coexist. `--json` adds an
`estimate` object to ordinary inspect fields, and `--top`/`--sort` only affect
the ordinary summary. `--estimate` and `--strict` are mutually exclusive because
strict reads weight payloads.

`diff` lists each tensor once in name order. The dtype column goes from baseline to
candidate. The byte delta is candidate payload size minus baseline payload size,
counting a missing tensor as zero bytes. JSON returns an array with one object per tensor.

Metrics compare stored values decoded as `f32` for matching shapes (F64, F32, F16,
BF16, I8 and U8). Integer values are compared directly, without applying scale
tensors. Matching same-dtype non-float tensors (`I64`, `I32`, `I16`, `U64`, `U32`,
`U16`, and `BOOL`) are compared for exact equality (and integer `max_abs_diff`)
rather than failing as unsupported. Unavailable metrics appear as `N/A` (`null`
in JSON), with a missing status or a reason. A zero norm leaves cosine similarity
undefined.

`sqnr_db` and `rmse` use the same formulas as `crushml run`, with the baseline as the
signal. Both need values that can be decoded as `f32`, so the non-float tensors above
show `N/A`. SQNR is also `N/A` when the tensors are identical (there is no noise) or
the baseline is all zeros (there is no signal). RMSE is `0` for identical tensors.

Use `--min-cosine <F64>` (finite, from -1 to 1) and/or `--max-abs <F64>`
(finite, non-negative) to gate a CI comparison. A tensor passes a limit at
equality; a requested metric that is unavailable for a matching name and shape
fails the check rather than silently passing. For same-dtype non-float tensors
with only exact equality or integer maximum absolute difference, only an
available numeric metric can satisfy its threshold. Missing or shape-mismatched
tensors fail only with `--strict`, which can also be used independently of the
metric limits. On a failed check, `diff` still writes the complete, unchanged
table or JSON array to stdout, reports violations on stderr, and exits with
status 1. Invalid threshold arguments exit with status 2. Without these flags,
`diff` remains a report-only command.

---

## Quantization fidelity metrics

The `run` summary table, `results.json`, `--json`, and `report.md` include SQNR
(signal-to-quantization-noise ratio in dB) and RMSE (root mean squared error)
for each variant, alongside cosine similarity. Both aggregate over all decoded
floating-point weights, not averages of per-tensor metrics; non-floating-point
tensors copied verbatim do not affect them. The terminal table shows SQNR to
two decimal places and RMSE to six, with `N/A` for unavailable values.

- `sqnr_db` = 10 × log₁₀(sum of squared original values / sum of squared errors).
  Higher is better, and negative values are possible. Exact nonzero
  reconstruction has +∞ SQNR; a zero reference with nonzero error has −∞;
  when both energies are zero the ratio is undefined. All these cases appear
  as `null` in JSON and `N/A` in Markdown.
- `rmse` = square root of (sum of squared errors / number of floating-point
  values). Lower is better; exact finite reconstruction has RMSE zero.
- Empty, mismatched or non-finite comparisons yield unavailable metrics
  (`null`/`N/A`), rather than misleading zeros. Older JSON reports lacking
  these fields remain readable.

The recommended variant still uses the existing cosine-drop budget.

### Artifact digests

`results.json` and `--json` include the SHA-256 digest of each variant that
`crushml run` writes, as `sha256`. To check the files after copying or
downloading them, run this in the run directory (needs `jq`):

```bash
jq -r '.variants[] | select(.sha256) | "\(.sha256)  \(.artifact | split("/") | last)"' results.json | sha256sum -c
```

`sha256` is `null` for the `fp32_baseline` of your own model, because the run
uses that file without writing it. Older reports without the field still load.

To gate a CI job on it, use `run --min-sqnr <DB>`. The run writes its files and
output as usual, then exits with code 1 if the recommended variant's SQNR is
below the limit. A value equal to the limit passes. Only a number can fail: an
N/A SQNR passes, for example when `fp32_baseline` is recommended because it is
an exact copy.

```bash
crushml run model.safetensors --min-sqnr 30
```

---

## CLI reference

| Command | Purpose |
| --- | --- |
| `crushml info [--json]` | Print the crate version, build target OS and architecture, and Rayon thread count. |
| `crushml doctor [--json]` | Diagnose the platform, active SIMD backend, Rayon thread count, and loopback HTTP bind availability. |
| `crushml run [OPTIONS] [MODEL_PATH]` | Compare compression variants for a local `.safetensors` file or [sharded checkpoint](#sharded-checkpoints). Use `--demo` to omit the path. |
| `crushml bundle <RESULTS_FILE> [--variant NAME] [--lang LANG] [-o DIR] [--overwrite]` | Regenerate loaders for a saved run. Existing files are replaced only with `--overwrite`. |
| `crushml inspect <MODEL_PATH> [--strict \| --estimate] [--json]` | Summarize checkpoint headers; optionally estimate sweep footprint or scan for non-finite values and empty tensors. |
| `crushml diff [OPTIONS] <BASELINE> <CANDIDATE>` | Compare two `.safetensors` checkpoints, two `.gguf` files, or two `.onnx` models tensor by tensor. |
| `crushml quantize <INPUT> --precision <PRECISION> -o <OUTPUT>` | Write one `.safetensors` file in `fp16`, `int8_tensor`, `int8_channel` or `int4_packed`. An existing output is never overwritten. |
| `crushml dequant <INPUT> -o <OUTPUT> [--strip-metadata]` | Reconstruct F32 weights. Metadata is preserved by default; `--strip-metadata` drops only keys starting with `crushml_`. |
| `crushml ui [OPTIONS] <RESULTS_FILE>` | Open an existing `results.json` from a previous run. |
| `crushml help [COMMAND]` | List commands or show help for one command. |

| Scope | Flag | Effect |
| --- | --- | --- |
| Root | `-V`, `--version` | Print the version. |
| Root and subcommands | `-h`, `--help` | Print help for the current command. |
| run | `-o`, `--output <DIR>` | Write artifacts and reports here (default `.crushml`). |
| run | `--format <FORMAT>` | Set the output artifact format: `safetensors` (default) or `gguf`. `gguf` does not support `--ui`, `--max-drop`, `--threads`, `--mmap`, `--block-size`, or `--min-sqnr`. |
| run | `--gguf-types <TYPES>` | Select GGUF encodings in output order. Requires `--format gguf`. Defaults to `q4_0,q8_0`. |
| run | `--max-drop <NUMBER>` | Set the largest cosine similarity drop allowed when choosing a winner (default `0.015`). |
| run | `--min-sqnr <DB>` | Exit with code 1 if the recommended variant's SQNR is below this many dB (any finite number). N/A passes. Cannot be combined with `--ui` or `--format gguf`. |
| inspect | `--estimate` | Header-only default-sweep disk and single-buffer footprint estimates; incompatible with `--strict`. |
| inspect | `--block-size <N>` | INT4 block size for estimates (default 32, power of two >= 8). |
| inspect | `--strict` | Scan all floating-point weights for NaN/Inf and detect empty tensors; print report then exit 1 if unhealthy. |
| diff | `--only-changed` | Hide exact matches with the same dtype and size in text or JSON. All rows still participate in threshold checks. |
| diff | `--summary-only` | Show counts and worst finite metrics instead of tensor rows (text or one JSON object). Counts cover all tensors, even with `--only-changed`; matched tensors not confirmed identical count as changed. Unavailable metrics are `N/A` in text or `null` in JSON. |
| diff | `--min-cosine <F64>` | Fail the comparison if a comparable tensor has cosine similarity below this limit. |
| diff | `--max-abs <F64>` | Fail the comparison if a comparable tensor has a greater maximum absolute difference. |
| diff | `--strict` | Also fail for missing or shape-mismatched tensors. |
| run | `--demo` | Benchmark the built-in model. |
| run | `-j`, `--threads <N>` | Use a dedicated Rayon pool with N workers (N ≥ 1) for the SafeTensors sweep. |
| run | `--mmap` | Read the input `.safetensors` file or sharded checkpoint via memory mapping (`memmap2`). Cannot be combined with `--demo` or `--format gguf`. |
| info, run, inspect, diff | `--json` | Print machine-readable JSON to standard output. |
| run | `--ui` | Launch the studio after compression. |
| run | `-q`, `--quiet` | Hide the summary table and studio banner. Errors and requested JSON are preserved. |
| run | `--no-browser` | With `--ui`, serve the studio without opening a browser. |
| run, ui | `--port <PORT>` | Set the studio port (default `8586`). On `run`, use with `--ui`. |
| ui | `--no-browser` | Start the server without opening a browser. |

`info --json` returns an object with `version`, `os`, `arch` (strings), and
`rayon_threads` (an integer). The Rayon count reflects the worker pool used by
crushml, including a configured `RAYON_NUM_THREADS` value. The existing
`crushml --version` flag still prints only the crate version.

Use `crushml run --demo --threads 1` and `crushml run --demo -j 4`
to compare worker counts for the SafeTensors sweep. Without this flag, Rayon uses its normal configuration
(including `RAYON_NUM_THREADS`). The flag does not modify the global Rayon pool.
The actual number of workers is printed in the text summary and recorded as
`rayon_threads` in both `results.json` and `--json` output. Older reports
without this field still load; their thread count is unknown.
The flag is not supported with
`--format gguf`, which exports sequentially.

### Memory-mapped reading (`--mmap`)

By default, `crushml run` uses the streaming `SafetensorsReader` (`File` seek/read),
which reads one tensor at a time without mapping the input file. Passing `--mmap`
switches to a read-only `memmap2` mapping on supported platforms (Windows, Linux,
and macOS) and borrows tensor slices directly to avoid intermediate raw-byte heap
copies. `--mmap` works for single `.safetensors` files and sharded checkpoints,
and is rejected when combined with `--demo` or `--format gguf`.

> **Safety requirement:** File-backed memory mappings are `unsafe` in Rust because
> concurrent external modification or truncation of the input file (or any shard)
> while `crushml` runs causes undefined behavior (`SIGBUS` on Unix or a page-error
> exception on Windows). Use `--mmap` only on stable, read-only local files; use
> the default streaming reader if the files may change concurrently.

Because `run_crush` already streams tensors one at a time, `--mmap` does not
replace full-file heap loading — it mainly avoids per-tensor `seek`/`read_exact`
calls and raw `Vec<u8>` copies. Mapped file pages still reserve virtual address
space and count toward resident working set / RSS when faulted in, and on Windows
an active mapping prevents deleting or renaming the file until the command exits.
Library callers opting into memory mapping must use the explicitly `unsafe`
`SafetensorsReader::open_mmap`, `CheckpointReader::open_mmap`, or
`crushml::run_crush_mmap` entry points.

### Hugging Face Hub downloads (`--features hf`)

Default builds do **not** include the outbound Hugging Face model-download client or its
HTTP/TLS dependencies (`crushml` still includes its local loopback HTTP studio dashboard).
Passing `hf://org/repo` to a default build exits with code `1` and an actionable hint to
rebuild with `--features hf` or download `model.safetensors` manually.

To enable downloading public single-file repositories directly in `crushml run`:

```bash
# Build or install with the optional feature enabled
cargo build --features hf
cargo install --path . --features hf

# Download (and cache) https://huggingface.co/<org>/<repo>/resolve/main/model.safetensors
cargo run --features hf -- run hf://org/repo
```

- **Scope:** Public repositories only, `main` revision, single `model.safetensors` file,
  and the `crushml run` command only. Authentication tokens, custom revisions/filenames,
  and automatic sharded checkpoint downloads are not supported.
- **Cache location and naming:** Cached under the user cache directory (`$XDG_CACHE_HOME`
  or `$HOME/.cache` on Linux, `%LOCALAPPDATA%` on Windows, `$HOME/Library/Caches` on
  macOS) at:
  `<cache_root>/crushml/hf/<hex(org)>/<hex(repo)>/model.safetensors`
  Lowercase hexadecimal encoding preserves exact case-sensitive repository identity,
  prevents collisions on case-insensitive filesystems, and avoids Windows reserved-name
  conflicts (note: very long `org`/`repo` pairs can hit legacy Windows 260-character
  `MAX_PATH` limits if long paths are disabled).
- **Reuse and manual refresh:** Valid cached files are reused indefinitely without making
  network requests. To refresh a model, delete its cached `model.safetensors` file and
  re-run.
- **Corrupted cache entries:** `crushml` never automatically deletes or overwrites an
  existing cache entry. If a cached file fails structural `.safetensors` validation,
  remove that file manually before re-running.
- **Filesystem requirements:** Downloads stream to a unique temporary file in the cache
  directory and are published via a no-clobber hard link, so the cache filesystem must
  support hard links. Keep the cache directory under trusted user control; path-based
  checks do not eliminate all filesystem TOCTOU races.
- **Safety with `--mmap`:** Do not modify or delete cached `model.safetensors` files
  while another `crushml` process is running with `--mmap`.
- **Timeouts and limits:** Downloads use explicit connect (`15s`), per-read (`60s`), and
  write (`15s`) timeouts, enforce HTTPS on every redirect hop (up to `5` hops), verify
  `Content-Length` when provided, enforce the official `100 MB` SafeTensors header-size
  limit, reject symlinks/reparse points in application-controlled cache paths, and
  structurally validate the `.safetensors` header before publishing. Structural validation
  is not cryptographic integrity verification.

## ONNX models

```bash
crushml run model.onnx
crushml run model.onnx --keep-fp16 embed,lm_head --skip-1d
```

Writes `model_fp16.onnx`, `model_int8_tensor.onnx` and `model_int8_channel.onnx` next to `results.json` and `report.md`, using a pure-Rust protobuf reader and writer.

- `FP16` stores the weights as `FLOAT16` and casts them back with `Cast` (opset 9+).
- `INT8` is weight-only QDQ: `INT8` weights read through `DequantizeLinear` (opset 10+ per tensor, 13+ per channel, along axis 0). Activations are not quantized, so no `QuantizeLinear` nodes are added.
- `--keep-fp16` matches local weight names by case insensitive substring, including in subgraphs. In INT8 variants, matches follow the FP16 rules. ONNX already skips vectors and scalars, so `--skip-1d` is optional.
- Only finite `FLOAT`/`FLOAT16` tensors of rank 2 or higher are rewritten, in initializers and in the `value` of `Constant` nodes. Biases, scalars and graph inputs stay as they are. `FP16` also skips weights that are already `FLOAT16` or out of its range.
- The subgraphs of `If`, `Loop` and `Scan` are included, up to 32 graphs deep. A weight in one is reported as `<output>:<attribute>:<name>`, for example `y:then_branch:w`, because two branches can use the same name. Sparse tensors and the bodies of model-local functions are left alone.
- A variant the model cannot support is skipped with a warning. Models before IR version 4, and models with external data files, are not supported.
- The metrics compare the rewritten weights with the originals, decoded from each written file. Accuracy is not measured, and the INT4, `--mmap` and GGUF options do not apply.

Compare two `.onnx` models with the same options as for `.safetensors` files:

```bash
crushml diff model.onnx .crushml/run-1735550000/model_int8_channel.onnx --min-cosine 0.99
```

- Tensors are matched by the name the operators use. A quantized weight is one row with its decoded values, so `w` is compared with `w` and not with `w__quantized`. Its dtype is the stored one (`F16` or `I8`), and its size includes scale and zero point.
- This follows `Cast`, and `INT8` `DequantizeLinear` with zero point 0 along axis 0 or per tensor. Weights quantized in another way are compared as they are stored.
- Types without numeric support, such as `STRING`, are only checked for equal data.
- `Constant` nodes are compared if they hold a float tensor of rank 2 or higher, and subgraphs are included. Sparse initializers and the operators are not compared.
- An `.onnx` model cannot be compared with a `.safetensors` checkpoint.

## Regenerate loaders from a saved run

```bash
crushml bundle path/to/results.json -o loaders
crushml bundle path/to/results.json --variant fp16 --lang py -o fp16-loader
```

The first command uses the recommended variant and writes `infer.rs`, `infer.ts`
and `infer.py`. Use `--lang rs`, `--lang ts` or `--lang py` for one language.
The output defaults to the current directory. By default, the command fails and
writes nothing if a target file already exists. Pass `--overwrite` to replace the
snippet files for the selected languages. Other files are left alone. A
directory, symlink or read-only file at a target path is refused.

Only the report is needed to generate the snippets. The command does not retrain,
quantize or copy weights. Run the Rust or Python loader from the directory
containing the selected safetensors file. Python requires `safetensors` and
`numpy`. The TypeScript example uses `onnxruntime-web` with a single flat input
and needs a separately exported ONNX model served at the corresponding URL
(e.g. `/model_fp16.onnx`). The report does not store input dimensions.

## Sharded checkpoints

Large Hugging Face models are split into files such as `model-00001-of-00002.safetensors`, listed in
`model.safetensors.index.json`. Pass the directory or any `*.index.json` file where a `.safetensors`
path is accepted (`run`, `run --format gguf` and `diff`):

    crushml run ./my-model/
    crushml run ./my-model/model.safetensors.index.json

- Metrics cover all shards together, and the baseline size is the sum of the shard files.
- Each variant is written as one unsharded file.
- Every shard must sit next to the index and hold exactly the tensors the index lists for it. Otherwise
  the command stops with an error, which usually means an incomplete download.

## GGUF Export

Export SafeTensors weights using Q4_0 and Q8_0 by default, or choose which encodings to compare.

    crushml run model.safetensors --format gguf
    crushml run model.safetensors --format gguf --gguf-types q4_0,q4_1,q5_0,q8_0,q8_1
    crushml run --demo --format gguf --gguf-types q8_0,q4_1 --json

Pass one or more of `q4_0`, `q4_1`, `q5_0`, `q8_0`, and `q8_1` in the order you want them reported. Empty, unknown, or duplicate entries cause the command to exit before writing files.

`Q8_1` is an intermediate GGML dot-product format. For fidelity checks, `crushml` reconstructs its elements as `q * d` and reports `cosine_similarity` and `max_abs_diff` for each file.

Tensors are read, converted and written one at a time, so memory use depends on the largest tensor and not on the size of the checkpoint.

SafeTensors remains the default format. GGUF export produces tensor containers, not inference-ready models.

## Shell completions

Generate tab-completion scripts after installing `crushml`.

### Bash

```bash
source <(crushml completions bash)
```

### Zsh

```zsh
mkdir -p ~/.zfunc
crushml completions zsh > ~/.zfunc/_crushml
```

Add `fpath=(~/.zfunc $fpath)` before `compinit` in your `.zshrc`.

### Fish

```fish
mkdir -p ~/.config/fish/completions
crushml completions fish > ~/.config/fish/completions/crushml.fish
```

### PowerShell

```powershell
crushml completions powershell | Out-String | Invoke-Expression
```

Bash and PowerShell commands enable completions for the current session.

## Library Usage

Six runnable examples in [`examples/`](examples/) use the library directly, without the CLI binary:

```bash
cargo run --example demo_sweep             # demo sweep; writes artifacts under .crushml/
cargo run --example safetensors_roundtrip  # write a .safetensors file, read it back, compare
cargo run --example diff_checkpoints       # compare two checkpoints
cargo run --example gguf_roundtrip         # export to GGUF and read it back
cargo run --example onnx_quantize          # quantize a tiny ONNX model to FP16 and INT8
cargo run --example dequant_roundtrip      # unpack INT4 back to F32 and check it
```

```rust
use crushml::{run_crush, CrushConfig};

fn main() -> Result<(), String> {
    let result = run_crush(&CrushConfig {
        demo: true,
        ..Default::default()
    })?;
    println!(
        "Recommended: {} ({:.2}x smaller)",
        result.recommended_variant, result.compression_ratio
    );
    Ok(())
}
```

---

## 3-Month Roadmap (`SWoC27`)

Detailed week-by-week plan in [**ROADMAP.md**](ROADMAP.md):

| Phase | Focus | Key Issues |
| :--- | :--- | :--- |
| **Month 1** | Formats, inspection, sensitivity, sharding, FP8 & CLI (`--variants`, `--best-only`, `inspect`, `diff`, **GGUF**) | `Easy`: [#51](https://github.com/yashmehla/crushml-rs/issues/51), [#5](https://github.com/yashmehla/crushml-rs/issues/5), [#11](https://github.com/yashmehla/crushml-rs/issues/11), [#12](https://github.com/yashmehla/crushml-rs/issues/12), [#20](https://github.com/yashmehla/crushml-rs/issues/20), [#21](https://github.com/yashmehla/crushml-rs/issues/21), [#22](https://github.com/yashmehla/crushml-rs/issues/22) · `Medium`: [#4](https://github.com/yashmehla/crushml-rs/issues/4), [#13](https://github.com/yashmehla/crushml-rs/issues/13), [#23](https://github.com/yashmehla/crushml-rs/issues/23), [#24](https://github.com/yashmehla/crushml-rs/issues/24), [#25](https://github.com/yashmehla/crushml-rs/issues/25) · `Hard`: [#1](https://github.com/yashmehla/crushml-rs/issues/1) |
| **Month 2** | Calibration (`--calib`), mixed precision (`--keep-fp16`), `criterion`, CI gate (`check`), INT4 clipping | `Easy`: [#3](https://github.com/yashmehla/crushml-rs/issues/3), [#14](https://github.com/yashmehla/crushml-rs/issues/14) · `Medium`: [#7](https://github.com/yashmehla/crushml-rs/issues/7), [#8](https://github.com/yashmehla/crushml-rs/issues/8), [#15](https://github.com/yashmehla/crushml-rs/issues/15) · `Hard`: [#16](https://github.com/yashmehla/crushml-rs/issues/16) |
| **Month 3** | Studio layer bars, `proptest`, pure-Rust `.onnx` QDQ rewriter, `ort` runtime, **`PyO3`** Python bindings | `Easy`: [#6](https://github.com/yashmehla/crushml-rs/issues/6), [#17](https://github.com/yashmehla/crushml-rs/issues/17) · `Medium`: [#18](https://github.com/yashmehla/crushml-rs/issues/18) · `Hard`: [#9](https://github.com/yashmehla/crushml-rs/issues/9), [#10](https://github.com/yashmehla/crushml-rs/issues/10), [#19](https://github.com/yashmehla/crushml-rs/issues/19) |

---

## FAQ & Troubleshooting

**Which tensor dtypes get quantized?**
Floating-point tensors (`F64`, `F32`, `F16`, `BF16`) are decoded and swept
through the `fp32_baseline`, `fp16`, `int8_tensor`, `int8_channel`, and
`int4_packed` variants. Everything else is left alone (see below).

`F8_E4M3` and `F8_E5M2` tensors can be read and decoded to `f32`, but they are
already one byte per value, so the sweep copies them through unchanged.

**What should I expect when quantizing `F16`, `BF16`, or `F64` checkpoints?**
All three are decoded to `f32` (`src/safetensors.rs` `decode_f32`) before
quantization, so precision and range limits apply at decode and quantize time:

- **`F16` input:** `fp16` round-trips cleanly within `±65504.0` (including `F16` subnormals).
  `int8_tensor`, `int8_channel`, and `int4_packed` apply symmetric quantization; because
  the smallest `F16` subnormal (`~5.96e-8`) is above the `1e-8` scale floor, even subnormal
  `F16` tensors remain non-zero when quantized to INT8/INT4.
- **`BF16` input:** `BF16` shares `F32`'s exponent range (`~±3.39e38`) with 7 mantissa bits.
  When writing the `fp16` variant, values outside `±65504.0` saturate to `±f16::MAX` instead
  of overflowing to `±inf`, and values below `F16`'s subnormal minimum (`~5.96e-8`) underflow
  to `0.0`. For INT8/INT4, tensors whose maximum absolute value is `<= 1e-8` (including
  `BF16` subnormals down to `~9.18e-41`) fall back to `scale = 1.0` and round to `0.0`.
- **`F64` input:** Decoded via `as f32`; finite values outside `f32::MAX` overflow to `±inf`
  before sanitization clamps them to `[f32::MIN, f32::MAX]` (or `[f16::MIN, f16::MAX]` for
  `fp16`), and tiny `F64` subnormals underflow to `0.0`.
- **Non-finite inputs:** During quantization, `NaN` maps to `0.0` and `±inf` clamps to
  `f32::MAX` / `f32::MIN` (then `±65504.0` for `fp16`), so quantized outputs stay finite.
  In sweep reports, non-finite `cosine_sim` / `max_abs_diff` values become `0.0`, and
  undefined `sqnr_db` / `rmse` metrics are omitted.

**Why are non-float tensors preserved verbatim?**
Tensors like `I64` `embeddings.position_ids`, other integer tensors, and
`BOOL` tensors hold exact values — indices and flags, not weights.
Quantizing them would corrupt those values, so they are copied unchanged
into every variant. That also means they still count toward each
variant's size, which is worth remembering if a model has large
non-float tensors and the size does not shrink as much as expected.

**How is `recommended_variant` chosen?**
It is the smallest variant whose cosine similarity drop
(`1 - cosine_sim`) is within `--max-drop`. If no smaller variant stays
within that budget, the recommendation falls back to `fp32_baseline`.

**How do I use `--max-drop`?**
Pass it to `run` to set that budget (default `0.015`):

```bash
# Stricter: only accept a variant that stays very close to FP32
crushml run model.safetensors --max-drop 0.005

# Looser: allow a smaller variant with a bigger fidelity drop
crushml run model.safetensors --max-drop 0.03
```

**The recommendation is `fp32_baseline`. Is something broken?**
Probably not — it means every smaller variant dropped more cosine
similarity than `--max-drop` allows. Check the Cosine Sim column in the
results table, then either raise `--max-drop` or keep the baseline.

**I get "Input file contains no floating-point weight tensors."**
The file has no `F64`/`F32`/`F16`/`BF16` tensors to quantize, so there
is nothing to sweep. Check that you pointed `crushml` at the model's
weight file (for example `model.safetensors`) or a shard index
(`model.safetensors.index.json`), not a config file.

Still stuck? See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report a
problem, and [ROADMAP.md](ROADMAP.md) for what is planned next.

---

## Optional BERT embedding evaluation (`--features eval`)

To evaluate BERT-style embedding models (such as `sentence-transformers/all-MiniLM-L6-v2`) locally without Python or ONNX Runtime, enable the opt-in `eval` Cargo feature:

```bash
cargo run --features eval -- eval <MODEL_DIR> --corpus <CORPUS_TXT> --queries <QUERIES_TXT> \
  [--variant <NAME>] [--min-recall <0.0..=1.0>] [--pooling mean|cls] [--batch-size <N>] [--json | --markdown]
```

| Option | Default | Description |
|---|---|---|
| `<MODEL_DIR>` | — | Local BERT directory containing `config.json`, `tokenizer.json`, and `model.safetensors` (or sharded `model.safetensors.index.json`). |
| `--corpus <CORPUS_TXT>` | — | UTF-8 text file with one corpus document per non-empty line. |
| `--queries <QUERIES_TXT>` | — | UTF-8 text file with one query per non-empty line. |
| `--variant <NAME>` | all quantized variants | Evaluate a single variant (`fp32_baseline`, `fp16`, `int8_tensor`, `int8_channel`, `int4_packed`) instead of all four quantized variants. |
| `--markdown` | off | Print a Markdown table and up to five worst queries per variant. Cannot be combined with `--json`. |
| `--min-recall <0.0..=1.0>` | none | Fail with exit code `1` if any evaluated variant falls below this `recall@k` threshold (`k = min(10, corpus.len())`). |
| `--pooling <mean\|cls>` | `mean` | Token pooling strategy (masked mean pooling or CLS token pooling). |
| `--batch-size <N>` | all texts | Maximum texts per forward pass, at least 1. Corpus and queries are batched separately in their original order. |
| `--json` | off | Emit structured JSON including `evaluation_mode: "dequantized_f32_weights"`, per-variant `recall@k`, `mrr_at_k`, `ndcg_at_k`, mean rank displacement, and the 5 most-changed queries. |

**Retrieval ranking metrics.** All three metrics compare the candidate's top-`k` against the FP32 reference (`k = min(10, corpus.len())`); scores are averaged across all queries, and the reported worst queries also include their individual scores.

- `recall@k` measures set overlap, regardless of rank order.
- `MRR@k` is the mean reciprocal rank of the FP32 first-ranked document: `1 / rank` if the candidate retrieves it within top-`k`, otherwise `0`.
- `NDCG@k` measures order using linear gains derived from FP32 rank. The reference's rank `r` (1-based) has gain `k - r + 1`; documents outside FP32 top-`k` have gain zero. DCG sums `gain / log2(candidate_rank + 1)`; NDCG divides that by the ideal DCG in FP32 order. These are surrogate relevance grades, not human relevance judgments.

The deterministic ranking tie-break remains ascending corpus index for equal cosine scores. Identical nonempty rankings give all three metrics `1.0`; reversing distinct ranks lowers MRR and NDCG even if recall stays `1.0`. A disjoint top-`k` gives zero for all three. The recall threshold and worst-query ordering are unchanged. Older JSON reports without the new fields deserialize with `0.0` defaults (not a measured score).

Running `crushml eval` on a binary built without `--features eval` exits with code `1` and prints instructions to rebuild with `--features eval`.

```bash
cargo clippy --all-targets --features eval -- -D warnings
cargo test --features eval
```

- **Zero impact on default builds:** Default `cargo build` and `cargo test` remain completely free of `candle` and `tokenizers` dependencies and preserve the crate MSRV (Rust 1.75).
- **Pure-Rust tokenizer backend & MSRV:** `--features eval` enables `candle-core`, `candle-nn`, `candle-transformers`, and `tokenizers` with `default-features = false, features = ["fancy-regex"]` (no `onig` / C++ regex toolchain required across Linux, macOS, and Windows). Building with `--features eval` requires **Rust 1.89+** due to transitive `candle` dependencies.
- **Evaluation mode:** `crushml::eval::BertEmbeddingModel` loads `config.json`, `tokenizer.json`, and `model.safetensors` (or sharded `model.safetensors.index.json`), quantizes and immediately dequantizes floating-point weights in memory for `fp16`, `int8_tensor`, `int8_channel`, and `int4_packed`, applies masked mean pooling (default) or CLS pooling plus L2 normalization, and labels every output batch with `evaluation_mode: "dequantized_f32_weights"` (measuring dequantized-weight numerical fidelity, not integer kernel execution or inference latency).
- **Drift per layer (library):** `BertEmbeddingModel::layer_drift(variant, &config)` compares the dequantized weights with the FP32 baseline and lists the embeddings, each encoder layer and the pooler with their cosine similarity, RMSE and share of the total error, largest first. Use it to find the layers to keep in `FP16` when `recall@k` drops. It measures weight error, not the effect on the final embeddings.

---

## Development & Contributing

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

See [CONTRIBUTING.md](CONTRIBUTING.md), join our [Discord community](https://discord.com/invite/ktxS69BRRW), and check our open [`SWoC27`](https://github.com/yashmehla/crushml-rs/labels/SWoC27) issues ([`Easy`](https://github.com/yashmehla/crushml-rs/labels/Easy) · [`Medium`](https://github.com/yashmehla/crushml-rs/labels/Medium) · [`Hard`](https://github.com/yashmehla/crushml-rs/labels/Hard)).

---

## License

MIT © [Yash Mehla](https://github.com/yashmehla)
