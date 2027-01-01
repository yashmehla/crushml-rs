//! Pure-Rust quantization primitives (FP16, symmetric INT8, packed INT4) and drift metrics.
//!
//! Quantize a row of weights with one shared scale and measure the rounding error.
//!
//! ```
//! use crushml::quantize::{dequantize_int8, max_abs_diff, quantize_int8_symmetric};
//!
//! let weights = [-1.0, 0.0, 0.5, 1.0];
//! let shape = [1, 4];
//! let packed = quantize_int8_symmetric(&weights, &shape, false);
//! let restored = dequantize_int8(&packed, &shape);
//! assert!(max_abs_diff(&weights, &restored) < 0.005);
//! ```

use half::f16;

/// Symmetric signed INT8 quantization result.
#[derive(Debug, Clone)]
pub struct Int8Tensor {
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub per_channel: bool,
}

/// Packed signed INT4 (-7..=7) quantization result (two nibbles per byte).
#[derive(Debug, Clone)]
pub struct Int4PackedTensor {
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
    pub len: usize,
}

fn sanitize_f32(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else if x == f32::INFINITY {
        f32::MAX
    } else if x == f32::NEG_INFINITY {
        f32::MIN
    } else {
        x
    }
}

/// Convert `f32` weights to IEEE 754 `f16` raw little-endian bytes.
pub fn quantize_fp16_bytes(weights: &[f32]) -> Vec<u8> {
    let f16_max = f16::MAX.to_f32();
    let f16_min = f16::MIN.to_f32();
    let mut out = Vec::with_capacity(weights.len() * 2);
    for &w in weights {
        let clamped = sanitize_f32(w).clamp(f16_min, f16_max);
        out.extend_from_slice(&f16::from_f32(clamped).to_le_bytes());
    }
    out
}

/// Dequantize IEEE 754 `f16` little-endian bytes back to `f32`.
pub fn dequantize_fp16_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

/// Quantize `weights` to signed `i8` using per-tensor or per-channel (row-wise) scales.
pub fn quantize_int8_symmetric(weights: &[f32], shape: &[usize], per_channel: bool) -> Int8Tensor {
    if per_channel && shape.len() >= 2 && shape[0] > 0 {
        let rows = shape[0];
        let cols = weights.len() / rows;
        let mut data = Vec::with_capacity(weights.len());
        let mut scales = Vec::with_capacity(rows);
        for r in 0..rows {
            let slice = &weights[r * cols..(r + 1) * cols];
            let max_abs = slice
                .iter()
                .map(|&x| sanitize_f32(x).abs())
                .fold(0.0_f32, f32::max);
            let scale = if max_abs > 1e-8 && max_abs.is_finite() {
                max_abs / 127.0
            } else {
                1.0
            };
            scales.push(scale);
            for &x in slice {
                let clean = sanitize_f32(x);
                data.push((clean / scale).round().clamp(-127.0, 127.0) as i8);
            }
        }
        return Int8Tensor {
            data,
            scales,
            per_channel: true,
        };
    }

    let max_abs = weights
        .iter()
        .map(|&x| sanitize_f32(x).abs())
        .fold(0.0_f32, f32::max);
    let scale = if max_abs > 1e-8 && max_abs.is_finite() {
        max_abs / 127.0
    } else {
        1.0
    };
    let data = weights
        .iter()
        .map(|&x| (sanitize_f32(x) / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    Int8Tensor {
        data,
        scales: vec![scale],
        per_channel: false,
    }
}

/// Dequantize [`Int8Tensor`] back to `f32`.
pub fn dequantize_int8(q: &Int8Tensor, shape: &[usize]) -> Vec<f32> {
    if q.per_channel && shape.len() >= 2 && q.scales.len() == shape[0] && shape[0] > 0 {
        let cols = q.data.len() / shape[0];
        let mut out = Vec::with_capacity(q.data.len());
        for (r, &scale) in q.scales.iter().enumerate() {
            for &v in &q.data[r * cols..(r + 1) * cols] {
                let val =
                    ((v as f64) * (scale as f64)).clamp(f32::MIN as f64, f32::MAX as f64) as f32;
                out.push(val);
            }
        }
        return out;
    }
    let scale = q.scales.first().copied().unwrap_or(1.0) as f64;
    q.data
        .iter()
        .map(|&v| ((v as f64) * scale).clamp(f32::MIN as f64, f32::MAX as f64) as f32)
        .collect()
}

/// Quantize `weights` into signed 4-bit nibbles (`-7..=7`) packed 2 values per byte.
pub fn quantize_int4_packed(weights: &[f32], block_size: usize) -> Int4PackedTensor {
    let bs = block_size.max(8);
    let mut scales = Vec::new();
    let mut q_vals = Vec::with_capacity(weights.len());

    for chunk in weights.chunks(bs) {
        let max_abs = chunk
            .iter()
            .map(|&x| sanitize_f32(x).abs())
            .fold(0.0_f32, f32::max);
        let scale = if max_abs > 1e-8 && max_abs.is_finite() {
            max_abs / 7.0
        } else {
            1.0
        };
        scales.push(scale);
        for &x in chunk {
            let clean = sanitize_f32(x);
            let q = (clean / scale).round().clamp(-7.0, 7.0) as i8;
            q_vals.push((q + 8) as u8);
        }
    }

    let mut packed = Vec::with_capacity(q_vals.len().div_ceil(2));
    for pair in q_vals.chunks(2) {
        let lo = pair[0] & 0x0F;
        let hi = pair.get(1).copied().unwrap_or(8) & 0x0F;
        packed.push(lo | (hi << 4));
    }
    Int4PackedTensor {
        packed,
        scales,
        len: weights.len(),
    }
}

/// Dequantize [`Int4PackedTensor`] back to `f32`.
pub fn dequantize_int4_packed(q: &Int4PackedTensor, block_size: usize) -> Vec<f32> {
    let bs = block_size.max(8);
    let mut out = Vec::with_capacity(q.len);
    for (idx, &byte) in q.packed.iter().enumerate() {
        let i0 = idx * 2;
        if i0 < q.len {
            let v0 = ((byte & 0x0F) as i8) - 8;
            let s0 = q.scales[i0 / bs] as f64;
            out.push(((v0 as f64) * s0).clamp(f32::MIN as f64, f32::MAX as f64) as f32);
        }
        let i1 = i0 + 1;
        if i1 < q.len {
            let v1 = (((byte >> 4) & 0x0F) as i8) - 8;
            let s1 = q.scales[i1 / bs] as f64;
            out.push(((v1 as f64) * s1).clamp(f32::MIN as f64, f32::MAX as f64) as f32);
        }
    }
    out
}

/// Compute cosine similarity between two equal-length slices.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = sanitize_f32(x) as f64;
        let yf = sanitize_f32(y) as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    let sim = dot / denom.max(1e-12);
    if sim.is_finite() {
        sim.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Return the dot product and norm product before applying a denominator floor.
pub(crate) fn cosine_terms(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    (dot, na.sqrt() * nb.sqrt())
}

/// Compute maximum absolute difference between two equal-length slices.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).fold(0.0_f64, |acc, (&x, &y)| {
        acc.max((x as f64 - y as f64).abs())
    })
}
