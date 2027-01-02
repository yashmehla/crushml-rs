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

use crate::safetensors::{f8_e4m3_to_f32, f8_e5m2_to_f32};

/// Return the SIMD backend selected by the runtime CPU feature detection.
pub fn active_simd_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "neon";
    }
    #[allow(unreachable_code)]
    "scalar"
}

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

/// Salience-weighted (AWQ-style) packed signed INT4 quantization result.
///
/// Stores the quantized packed nibbles and block scales alongside positive
/// per-channel scaling factors (`channel_scales`, length equal to the last
/// dimension of `shape`) folded back during dequantization.
#[derive(Debug, Clone)]
pub struct Int4SalienceTensor {
    pub packed: Int4PackedTensor,
    pub channel_scales: Vec<f32>,
    pub shape: Vec<usize>,
    pub block_size: usize,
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

/// Pure-Rust deterministic PRNG (SplitMix64) for reproducible stochastic rounding.
#[derive(Debug, Clone, Copy)]
pub struct StochasticRng {
    state: u64,
}

impl StochasticRng {
    /// Create a deterministic generator from `seed`.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Return the next uniformly distributed 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Return a uniform sample in `[0.0, 1.0)` with 53-bit precision.
    pub fn next_unit_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[inline]
fn next_f16_up(h: f16) -> f16 {
    let bits = h.to_bits();
    if h == f16::MAX {
        return h;
    }
    if bits == 0x8000 || bits == 0x0000 {
        return f16::from_bits(0x0001);
    }
    if (bits & 0x8000) != 0 {
        f16::from_bits(bits - 1)
    } else {
        f16::from_bits(bits + 1)
    }
}

#[inline]
fn next_f16_down(h: f16) -> f16 {
    let bits = h.to_bits();
    if h == f16::MIN {
        return h;
    }
    if bits == 0x0000 || bits == 0x8000 {
        return f16::from_bits(0x8001);
    }
    if (bits & 0x8000) != 0 {
        f16::from_bits(bits + 1)
    } else {
        f16::from_bits(bits - 1)
    }
}

#[inline]
fn stochastic_round_int(x: f32, lo: f64, hi: f64, rng: &mut StochasticRng) -> f64 {
    let v = (x as f64).clamp(lo, hi);
    let floor = v.floor();
    let frac = v - floor;
    if frac == 0.0 {
        return floor;
    }
    let rounded = if rng.next_unit_f64() < frac {
        floor + 1.0
    } else {
        floor
    };
    rounded.clamp(lo, hi)
}

/// Convert `f32` weights to IEEE 754 `f16` bytes using deterministic unbiased stochastic rounding.
pub fn quantize_fp16_bytes_stochastic(weights: &[f32], seed: u64) -> Vec<u8> {
    let f16_max = f16::MAX.to_f32();
    let f16_min = f16::MIN.to_f32();
    let mut rng = StochasticRng::new(seed);
    let mut out = Vec::with_capacity(weights.len() * 2);

    for &w in weights {
        let clamped = sanitize_f32(w).clamp(f16_min, f16_max);
        let nearest = f16::from_f32(clamped);
        let nearest_f32 = nearest.to_f32();
        let chosen = if nearest_f32 == clamped {
            nearest
        } else {
            let (low, high) = if nearest_f32 < clamped {
                (nearest, next_f16_up(nearest))
            } else {
                (next_f16_down(nearest), nearest)
            };
            let lo_f = low.to_f32() as f64;
            let hi_f = high.to_f32() as f64;
            let span = hi_f - lo_f;
            if span <= 0.0 {
                nearest
            } else {
                let prob_high = ((clamped as f64) - lo_f) / span;
                if rng.next_unit_f64() < prob_high {
                    high
                } else {
                    low
                }
            }
        };
        out.extend_from_slice(&chosen.to_le_bytes());
    }
    out
}

/// Quantize `weights` to symmetric signed `i8` using deterministic stochastic rounding.
pub fn quantize_int8_symmetric_stochastic(
    weights: &[f32],
    shape: &[usize],
    per_channel: bool,
    seed: u64,
) -> Int8Tensor {
    let mut rng = StochasticRng::new(seed);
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
                let q = stochastic_round_int(sanitize_f32(x) / scale, -127.0, 127.0, &mut rng);
                data.push(q as i8);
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
        .map(|&x| stochastic_round_int(sanitize_f32(x) / scale, -127.0, 127.0, &mut rng) as i8)
        .collect();
    Int8Tensor {
        data,
        scales: vec![scale],
        per_channel: false,
    }
}

/// Quantize `weights` to packed signed INT4 (`-7..=7`) using deterministic stochastic rounding.
pub fn quantize_int4_packed_stochastic(
    weights: &[f32],
    block_size: usize,
    seed: u64,
) -> Int4PackedTensor {
    let block = block_size.max(1);
    let mut rng = StochasticRng::new(seed);
    let mut scales = Vec::with_capacity(weights.len().div_ceil(block));
    let mut q_vals = Vec::with_capacity(weights.len());

    for chunk in weights.chunks(block) {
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
            let q = stochastic_round_int(sanitize_f32(x) / scale, -7.0, 7.0, &mut rng) as i8;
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

/// Encode a single `f32` value into OCP FP8 E4M3FN (`F8_E4M3`, exponent bias 7).
///
/// Matches the safetensors `F8_E4M3` layout: no infinities, finite values saturate
/// to `±448.0` (`0x7E` / `0xFE`), `NaN` encodes as `0x7F` / `0xFF`, signed zeros
/// are preserved (`0x00` / `0x80`), and ties round to nearest even.
#[inline]
fn f32_to_f8_e4m3(x: f32) -> u8 {
    // 448.0_f32 = 1.75 * 2^8 => exponent 135 (0x87), mantissa 0b110_0000... => 0x43E0_0000
    const E4M3_MAX_F32_BITS: u32 = 0x43E0_0000;
    const F32_INF_BITS: u32 = 0x7F80_0000;

    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;

    if abs_bits > F32_INF_BITS {
        return sign | 0x7F;
    }
    if abs_bits >= E4M3_MAX_F32_BITS {
        return sign | 0x7E;
    }
    if abs_bits == 0 {
        return sign;
    }

    let f32_exp = ((abs_bits >> 23) & 0xFF) as i32;
    let f32_mant = abs_bits & 0x007F_FFFF;
    let e4_exp = f32_exp - 120; // (f32_exp - 127) + 7

    if e4_exp >= 1 {
        let mant3 = f32_mant >> 20;
        let rem = f32_mant & 0x000F_FFFF;
        let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (mant3 & 1) == 1);
        let packed = (((e4_exp as u32) << 3) | mant3) + u32::from(round_up);
        return sign | (packed as u8);
    }

    // Subnormal or underflow: smallest positive E4M3 subnormal is 2^-9;
    // half of that is 2^-10 (f32_exp == 117, mant == 0).
    if f32_exp < 117 {
        return sign;
    }

    let sig = 0x0080_0000 | f32_mant;
    let shift = (141 - f32_exp) as u32; // in 21..=24
    let sub = sig >> shift;
    let half = 1u32 << (shift - 1);
    let rem = sig & ((1u32 << shift) - 1);
    let round_up = rem > half || (rem == half && (sub & 1) == 1);
    sign | ((sub + u32::from(round_up)) as u8)
}

/// Encode a single `f32` value into IEEE-like FP8 E5M2 (`F8_E5M2`, exponent bias 15).
///
/// Matches the safetensors `F8_E5M2` layout: max finite `±57344.0` (`0x7B` / `0xFB`),
/// overflows and infinities encode as `±Inf` (`0x7C` / `0xFC`), `NaN` encodes as
/// `0x7E` / `0xFE`, signed zeros are preserved (`0x00` / `0x80`), and ties round
/// to nearest even.
#[inline]
fn f32_to_f8_e5m2(x: f32) -> u8 {
    const F32_INF_BITS: u32 = 0x7F80_0000;

    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;

    if abs_bits > F32_INF_BITS {
        return sign | 0x7E;
    }
    if abs_bits == F32_INF_BITS {
        return sign | 0x7C;
    }
    if abs_bits == 0 {
        return sign;
    }

    let f32_exp = ((abs_bits >> 23) & 0xFF) as i32;
    let f32_mant = abs_bits & 0x007F_FFFF;
    let e5_exp = f32_exp - 112; // (f32_exp - 127) + 15

    if e5_exp >= 31 {
        return sign | 0x7C;
    }

    if e5_exp >= 1 {
        let mant2 = f32_mant >> 21;
        let rem = f32_mant & 0x001F_FFFF;
        let round_up = rem > 0x0010_0000 || (rem == 0x0010_0000 && (mant2 & 1) == 1);
        let packed = (((e5_exp as u32) << 2) | mant2) + u32::from(round_up);
        return sign | (packed as u8);
    }

    // Subnormal or underflow: smallest positive E5M2 subnormal is 2^-16;
    // half of that is 2^-17 (f32_exp == 110, mant == 0).
    if f32_exp < 110 {
        return sign;
    }

    let sig = 0x0080_0000 | f32_mant;
    let shift = (134 - f32_exp) as u32; // in 22..=24
    let sub = sig >> shift;
    let half = 1u32 << (shift - 1);
    let rem = sig & ((1u32 << shift) - 1);
    let round_up = rem > half || (rem == half && (sub & 1) == 1);
    sign | ((sub + u32::from(round_up)) as u8)
}

/// Encode `f32` weights into FP8 E4M3FN (`F8_E4M3`) bytes with finite saturation at `±448.0`.
pub fn quantize_f8_e4m3(weights: &[f32]) -> Vec<u8> {
    weights.iter().map(|&w| f32_to_f8_e4m3(w)).collect()
}

/// Decode FP8 E4M3FN (`F8_E4M3`) bytes back to `f32`.
pub fn dequantize_f8_e4m3(bytes: &[u8]) -> Vec<f32> {
    bytes.iter().map(|&b| f8_e4m3_to_f32(b)).collect()
}

/// Encode `f32` weights into FP8 E5M2 (`F8_E5M2`) bytes (max finite `±57344.0`, IEEE Inf/NaN).
pub fn quantize_f8_e5m2(weights: &[f32]) -> Vec<u8> {
    weights.iter().map(|&w| f32_to_f8_e5m2(w)).collect()
}

/// Decode FP8 E5M2 (`F8_E5M2`) bytes back to `f32`.
pub fn dequantize_f8_e5m2(bytes: &[u8]) -> Vec<f32> {
    bytes.iter().map(|&b| f8_e5m2_to_f32(b)).collect()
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

#[inline]
fn dequantize_int8_slice_scalar(data: &[i8], scale: f32, out: &mut [f32]) {
    let s = scale as f64;
    for (&v, dst) in data.iter().zip(out.iter_mut()) {
        *dst = ((v as f64) * s).clamp(f32::MIN as f64, f32::MAX as f64) as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequantize_int8_slice_avx2(data: &[i8], scale: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;

    let len = data.len();
    let chunks = len / 8;
    let vscale = _mm256_set1_ps(scale);
    let vmin = _mm256_set1_ps(f32::MIN);
    let vmax = _mm256_set1_ps(f32::MAX);

    let src_ptr = data.as_ptr();
    let dst_ptr = out.as_mut_ptr();

    for i in 0..chunks {
        let offset = i * 8;
        let bytes = _mm_loadl_epi64(src_ptr.add(offset) as *const __m128i);
        let ints = _mm256_cvtepi8_epi32(bytes);
        let floats = _mm256_cvtepi32_ps(ints);
        let scaled = _mm256_mul_ps(floats, vscale);
        let clamped = _mm256_min_ps(_mm256_max_ps(scaled, vmin), vmax);
        _mm256_storeu_ps(dst_ptr.add(offset), clamped);
    }

    let rem = chunks * 8;
    if rem < len {
        dequantize_int8_slice_scalar(&data[rem..], scale, &mut out[rem..]);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dequantize_int8_slice_neon(data: &[i8], scale: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;

    let len = data.len();
    let chunks = len / 8;
    let vmin = vdupq_n_f32(f32::MIN);
    let vmax = vdupq_n_f32(f32::MAX);

    let src_ptr = data.as_ptr();
    let dst_ptr = out.as_mut_ptr();

    for i in 0..chunks {
        let offset = i * 8;
        let v8 = vld1_s8(src_ptr.add(offset));
        let v16 = vmovl_s8(v8);
        let lo32 = vmovl_s16(vget_low_s16(v16));
        let hi32 = vmovl_s16(vget_high_s16(v16));

        let flo = vmaxq_f32(
            vminq_f32(vmulq_n_f32(vcvtq_f32_s32(lo32), scale), vmax),
            vmin,
        );
        let fhi = vmaxq_f32(
            vminq_f32(vmulq_n_f32(vcvtq_f32_s32(hi32), scale), vmax),
            vmin,
        );

        vst1q_f32(dst_ptr.add(offset), flo);
        vst1q_f32(dst_ptr.add(offset + 4), fhi);
    }

    let rem = chunks * 8;
    if rem < len {
        dequantize_int8_slice_scalar(&data[rem..], scale, &mut out[rem..]);
    }
}

#[inline]
fn dequantize_int8_slice(data: &[i8], scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if active_simd_backend() == "avx2" {
            // SAFETY: AVX2 support was verified at runtime and slice bounds match.
            unsafe { dequantize_int8_slice_avx2(data, scale, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice bounds match.
        unsafe { dequantize_int8_slice_neon(data, scale, out) };
        return;
    }
    #[allow(unreachable_code)]
    dequantize_int8_slice_scalar(data, scale, out);
}

#[cfg(test)]
pub(crate) fn dequantize_int8_scalar(q: &Int8Tensor, shape: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0_f32; q.data.len()];
    if q.per_channel && shape.len() >= 2 && q.scales.len() == shape[0] && shape[0] > 0 {
        let cols = q.data.len() / shape[0];
        for (r, &scale) in q.scales.iter().enumerate() {
            let start = r * cols;
            dequantize_int8_slice_scalar(
                &q.data[start..start + cols],
                scale,
                &mut out[start..start + cols],
            );
        }
        return out;
    }
    let scale = q.scales.first().copied().unwrap_or(1.0);
    dequantize_int8_slice_scalar(&q.data, scale, &mut out);
    out
}

/// Dequantize [`Int8Tensor`] back to `f32` using SIMD acceleration with scalar fallback.
pub fn dequantize_int8(q: &Int8Tensor, shape: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0_f32; q.data.len()];
    if q.per_channel && shape.len() >= 2 && q.scales.len() == shape[0] && shape[0] > 0 {
        let cols = q.data.len() / shape[0];
        for (r, &scale) in q.scales.iter().enumerate() {
            let start = r * cols;
            dequantize_int8_slice(
                &q.data[start..start + cols],
                scale,
                &mut out[start..start + cols],
            );
        }
        return out;
    }
    let scale = q.scales.first().copied().unwrap_or(1.0);
    dequantize_int8_slice(&q.data, scale, &mut out);
    out
}

/// Quantize `weights` into signed 4-bit nibbles (`-7..=7`) packed 2 values per byte.
pub fn quantize_int4_packed(weights: &[f32], block_size: usize) -> Int4PackedTensor {
    quantize_int4_packed_with_clip_search(weights, block_size, false)
}

/// Quantize `weights` into signed 4-bit nibbles (`-7..=7`) with optional
/// per-block MSE-optimal clipping ratio search over `[0.85, 0.90, 0.95, 1.0]`.
pub fn quantize_int4_packed_with_clip_search(
    weights: &[f32],
    block_size: usize,
    clip_search: bool,
) -> Int4PackedTensor {
    const CLIP_RATIOS: [f32; 4] = [0.85, 0.90, 0.95, 1.0];

    let bs = block_size.max(8);
    let mut scales = Vec::new();
    let mut q_vals = Vec::with_capacity(weights.len());

    for chunk in weights.chunks(bs) {
        let max_abs = chunk
            .iter()
            .map(|&x| sanitize_f32(x).abs())
            .fold(0.0_f32, f32::max);

        let scale = if max_abs > 1e-8 && max_abs.is_finite() {
            if clip_search {
                let mut best_scale = max_abs / 7.0;
                let mut best_mse = f64::INFINITY;
                for ratio in CLIP_RATIOS {
                    let cand_scale = (max_abs * ratio) / 7.0;
                    if cand_scale <= 0.0 || !cand_scale.is_finite() {
                        continue;
                    }
                    let mut sq_err = 0.0_f64;
                    for &x in chunk {
                        let clean = sanitize_f32(x);
                        let q = (clean / cand_scale).round().clamp(-7.0, 7.0);
                        let recon = q * cand_scale;
                        let diff = (clean - recon) as f64;
                        sq_err += diff * diff;
                    }
                    if sq_err < best_mse {
                        best_mse = sq_err;
                        best_scale = cand_scale;
                    }
                }
                best_scale
            } else {
                max_abs / 7.0
            }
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

#[inline]
fn dequantize_int4_block_scalar(packed_bytes: &[u8], elem_len: usize, scale: f32, out: &mut [f32]) {
    let s = scale as f64;
    for (idx, &byte) in packed_bytes.iter().enumerate() {
        let i0 = idx * 2;
        if i0 < elem_len {
            let v0 = ((byte & 0x0F) as i8) - 8;
            out[i0] = ((v0 as f64) * s).clamp(f32::MIN as f64, f32::MAX as f64) as f32;
        }
        let i1 = i0 + 1;
        if i1 < elem_len {
            let v1 = (((byte >> 4) & 0x0F) as i8) - 8;
            out[i1] = ((v1 as f64) * s).clamp(f32::MIN as f64, f32::MAX as f64) as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequantize_int4_block_avx2(
    packed_bytes: &[u8],
    elem_len: usize,
    scale: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    // Each packed byte produces 2 f32 values; process 8 bytes (16 f32s) per iteration.
    let full_byte_chunks = (elem_len / 16).min(packed_bytes.len() / 8);
    let mask_lo = _mm256_set1_epi32(0x0F);
    let offset8 = _mm256_set1_epi32(8);
    let vscale = _mm256_set1_ps(scale);
    let vmin = _mm256_set1_ps(f32::MIN);
    let vmax = _mm256_set1_ps(f32::MAX);

    let src_ptr = packed_bytes.as_ptr();
    let dst_ptr = out.as_mut_ptr();

    for c in 0..full_byte_chunks {
        let byte_off = c * 8;
        let out_off = c * 16;

        let raw8 = _mm_loadl_epi64(src_ptr.add(byte_off) as *const __m128i);
        let bytes32 = _mm256_cvtepu8_epi32(raw8);

        let lo_nibbles = _mm256_sub_epi32(_mm256_and_si256(bytes32, mask_lo), offset8);
        let hi_nibbles = _mm256_sub_epi32(_mm256_srli_epi32(bytes32, 4), offset8);

        // Interleave even (lo) and odd (hi) lanes in [0..7] and [8..15] order.
        let interleaved_lo = _mm256_unpacklo_epi32(lo_nibbles, hi_nibbles);
        let interleaved_hi = _mm256_unpackhi_epi32(lo_nibbles, hi_nibbles);
        let first8 = _mm256_permute2x128_si256(interleaved_lo, interleaved_hi, 0x20);
        let second8 = _mm256_permute2x128_si256(interleaved_lo, interleaved_hi, 0x31);

        let f0 = _mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(first8), vscale), vmin),
            vmax,
        );
        let f1 = _mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(second8), vscale), vmin),
            vmax,
        );

        _mm256_storeu_ps(dst_ptr.add(out_off), f0);
        _mm256_storeu_ps(dst_ptr.add(out_off + 8), f1);
    }

    let done_bytes = full_byte_chunks * 8;
    let done_elems = full_byte_chunks * 16;
    if done_elems < elem_len {
        dequantize_int4_block_scalar(
            &packed_bytes[done_bytes..],
            elem_len - done_elems,
            scale,
            &mut out[done_elems..],
        );
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dequantize_int4_block_neon(
    packed_bytes: &[u8],
    elem_len: usize,
    scale: f32,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;

    let full_byte_chunks = (elem_len / 16).min(packed_bytes.len() / 8);
    let mask_lo = vdup_n_u8(0x0F);
    let offset8 = vdupq_n_s16(8);
    let vmin = vdupq_n_f32(f32::MIN);
    let vmax = vdupq_n_f32(f32::MAX);

    let src_ptr = packed_bytes.as_ptr();
    let dst_ptr = out.as_mut_ptr();

    for c in 0..full_byte_chunks {
        let byte_off = c * 8;
        let out_off = c * 16;

        let raw8 = vld1_u8(src_ptr.add(byte_off));
        let lo_u8 = vand_u8(raw8, mask_lo);
        let hi_u8 = vshr_n_u8(raw8, 4);

        let zipped = vzip_u8(lo_u8, hi_u8);
        let first8_s16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(zipped.0)), offset8);
        let second8_s16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(zipped.1)), offset8);

        let f0 = vmaxq_f32(
            vminq_f32(
                vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(first8_s16))), scale),
                vmax,
            ),
            vmin,
        );
        let f1 = vmaxq_f32(
            vminq_f32(
                vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(first8_s16))), scale),
                vmax,
            ),
            vmin,
        );
        let f2 = vmaxq_f32(
            vminq_f32(
                vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(second8_s16))), scale),
                vmax,
            ),
            vmin,
        );
        let f3 = vmaxq_f32(
            vminq_f32(
                vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(second8_s16))), scale),
                vmax,
            ),
            vmin,
        );

        vst1q_f32(dst_ptr.add(out_off), f0);
        vst1q_f32(dst_ptr.add(out_off + 4), f1);
        vst1q_f32(dst_ptr.add(out_off + 8), f2);
        vst1q_f32(dst_ptr.add(out_off + 12), f3);
    }

    let done_bytes = full_byte_chunks * 8;
    let done_elems = full_byte_chunks * 16;
    if done_elems < elem_len {
        dequantize_int4_block_scalar(
            &packed_bytes[done_bytes..],
            elem_len - done_elems,
            scale,
            &mut out[done_elems..],
        );
    }
}

#[inline]
fn dequantize_int4_block(packed_bytes: &[u8], elem_len: usize, scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if active_simd_backend() == "avx2" {
            // SAFETY: AVX2 support was verified at runtime and slice bounds match.
            unsafe { dequantize_int4_block_avx2(packed_bytes, elem_len, scale, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice bounds match.
        unsafe { dequantize_int4_block_neon(packed_bytes, elem_len, scale, out) };
        return;
    }
    #[allow(unreachable_code)]
    dequantize_int4_block_scalar(packed_bytes, elem_len, scale, out);
}

#[cfg(test)]
pub(crate) fn dequantize_int4_packed_scalar(q: &Int4PackedTensor, block_size: usize) -> Vec<f32> {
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

/// Dequantize [`Int4PackedTensor`] back to `f32` using SIMD acceleration with scalar fallback.
pub fn dequantize_int4_packed(q: &Int4PackedTensor, block_size: usize) -> Vec<f32> {
    let bs = block_size.max(8);
    let mut out = vec![0.0_f32; q.len];
    if q.len == 0 {
        return out;
    }

    // Ensure bs is even so each block aligns cleanly on byte boundaries (2 nibbles/byte).
    if bs % 2 == 0 {
        let bytes_per_block = bs / 2;
        for (block_idx, &scale) in q.scales.iter().enumerate() {
            let elem_start = block_idx * bs;
            if elem_start >= q.len {
                break;
            }
            let elem_len = (q.len - elem_start).min(bs);
            let byte_start = block_idx * bytes_per_block;
            let byte_end = (byte_start + elem_len.div_ceil(2)).min(q.packed.len());
            dequantize_int4_block(
                &q.packed[byte_start..byte_end],
                elem_len,
                scale,
                &mut out[elem_start..elem_start + elem_len],
            );
        }
        return out;
    }

    for (idx, &byte) in q.packed.iter().enumerate() {
        let i0 = idx * 2;
        if i0 < q.len {
            let v0 = ((byte & 0x0F) as i8) - 8;
            let s0 = q.scales[i0 / bs] as f64;
            out[i0] = ((v0 as f64) * s0).clamp(f32::MIN as f64, f32::MAX as f64) as f32;
        }
        let i1 = i0 + 1;
        if i1 < q.len {
            let v1 = (((byte >> 4) & 0x0F) as i8) - 8;
            let s1 = q.scales[i1 / bs] as f64;
            out[i1] = ((v1 as f64) * s1).clamp(f32::MIN as f64, f32::MAX as f64) as f32;
        }
    }
    out
}

fn validate_salience_inputs(
    weights_len: usize,
    shape: &[usize],
    importance_len: usize,
) -> Result<usize, String> {
    if shape.is_empty() {
        return Err("Shape must have at least one dimension.".to_string());
    }
    let expected_len = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "Shape product overflows usize.".to_string())?;
    let in_features = *shape.last().unwrap_or(&0);
    if in_features == 0 {
        return Err("Input channel dimension (last axis) must be non-zero.".to_string());
    }
    if expected_len == 0 {
        return Err("Shape must contain a non-zero number of elements.".to_string());
    }
    if expected_len != weights_len {
        return Err(format!(
            "Shape product ({expected_len}) does not match weights length ({weights_len})."
        ));
    }
    if importance_len != in_features {
        return Err(format!(
            "channel_importance length ({importance_len}) does not match input channel dimension ({in_features})."
        ));
    }
    Ok(in_features)
}

fn salience_weighted_sse(
    clean_weights: &[f32],
    recon: &[f32],
    norm_imp_sq: &[f64],
    in_features: usize,
) -> f64 {
    let mut err = 0.0_f64;
    for (idx, (&w, &r)) in clean_weights.iter().zip(recon.iter()).enumerate() {
        let diff = w as f64 - r as f64;
        err += norm_imp_sq[idx % in_features] * diff * diff;
    }
    err
}

/// Quantize `weights` into packed signed INT4 (`-7..=7`) using AWQ-style
/// salience-weighted per-channel scaling.
///
/// The last dimension of `shape` is treated as the input-channel axis and must
/// match `channel_importance.len()`. Each channel `j` is multiplied by a
/// positive scale `s_j = (importance_j / geo_mean)^alpha` before calling
/// [`quantize_int4_packed_with_clip_search`], and [`dequantize_int4_salience`]
/// folds `1.0 / s_j` back on reconstruction. `alpha` is searched over
/// `[0.0, 0.1, ..., 1.0]` (including unweighted baseline `alpha = 0.0`) to
/// minimize importance-weighted squared reconstruction error.
///
/// Zero, negative, and non-finite entries in `channel_importance` are handled
/// safely without panicking or producing `NaN`/`Inf` scales. If no entry is
/// positive and finite, or if all entries are identical, unit scales are used.
pub fn quantize_int4_salience(
    weights: &[f32],
    shape: &[usize],
    block_size: usize,
    channel_importance: &[f32],
) -> Result<Int4SalienceTensor, String> {
    const ALPHA_GRID: [f64; 11] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
    const MIN_CHANNEL_SCALE: f64 = 1e-6;
    const MAX_CHANNEL_SCALE: f64 = 1e6;

    let in_features = validate_salience_inputs(weights.len(), shape, channel_importance.len())?;
    let bs = block_size.max(8);
    let clean_weights: Vec<f32> = weights.iter().map(|&w| sanitize_f32(w)).collect();

    let mut imp_f64 = Vec::with_capacity(in_features);
    let mut log_sum = 0.0_f64;
    let mut pos_count = 0usize;
    let mut max_imp = 0.0_f64;
    for &raw in channel_importance {
        let v = raw as f64;
        if v.is_finite() && v > 0.0 {
            imp_f64.push(v);
            log_sum += v.ln();
            pos_count += 1;
            if v > max_imp {
                max_imp = v;
            }
        } else {
            imp_f64.push(0.0);
        }
    }

    let unit_scales = vec![1.0_f32; in_features];
    let baseline = Int4SalienceTensor {
        packed: quantize_int4_packed_with_clip_search(&clean_weights, bs, false),
        channel_scales: unit_scales.clone(),
        shape: shape.to_vec(),
        block_size: bs,
    };
    if pos_count == 0 || max_imp <= 0.0 || !max_imp.is_finite() {
        return Ok(baseline);
    }

    let geo_mean = (log_sum / pos_count as f64).exp();
    if !geo_mean.is_finite() || geo_mean <= 0.0 {
        return Ok(baseline);
    }

    let norm_imp_sq: Vec<f64> = imp_f64
        .iter()
        .map(|&v| {
            let n = v / max_imp;
            n * n
        })
        .collect();
    let ratios: Vec<f64> = imp_f64
        .iter()
        .map(|&v| if v > 0.0 { v / geo_mean } else { 1.0 })
        .collect();
    let is_uniform = ratios.iter().all(|&r| (r - 1.0).abs() <= 1e-12);
    if is_uniform {
        return Ok(baseline);
    }

    let mut best = baseline;
    let mut best_err = salience_weighted_sse(
        &clean_weights,
        &dequantize_int4_salience(&best),
        &norm_imp_sq,
        in_features,
    );
    let mut scaled_weights = vec![0.0_f32; clean_weights.len()];

    for &alpha in &ALPHA_GRID {
        let scales: Vec<f32> = if alpha == 0.0 {
            unit_scales.clone()
        } else {
            ratios
                .iter()
                .map(|&r| {
                    let s = r.powf(alpha).clamp(MIN_CHANNEL_SCALE, MAX_CHANNEL_SCALE) as f32;
                    if s.is_finite() && s > 0.0 {
                        s
                    } else {
                        1.0
                    }
                })
                .collect()
        };

        let mut overflowed = false;
        for (idx, (&w, dst)) in clean_weights
            .iter()
            .zip(scaled_weights.iter_mut())
            .enumerate()
        {
            let sv = (w as f64) * (scales[idx % in_features] as f64);
            if !sv.is_finite() || sv.abs() > f32::MAX as f64 {
                overflowed = true;
                break;
            }
            *dst = sv as f32;
        }
        if overflowed {
            continue;
        }

        let clip_options: &[bool] = if alpha == 0.0 {
            &[true]
        } else {
            &[false, true]
        };
        for &clip_search in clip_options {
            let cand = Int4SalienceTensor {
                packed: quantize_int4_packed_with_clip_search(&scaled_weights, bs, clip_search),
                channel_scales: scales.clone(),
                shape: shape.to_vec(),
                block_size: bs,
            };
            let recon = dequantize_int4_salience(&cand);
            let err = salience_weighted_sse(&clean_weights, &recon, &norm_imp_sq, in_features);
            if err.is_finite() && err < best_err {
                best_err = err;
                best = cand;
            }
        }
    }

    Ok(best)
}

/// Dequantize [`Int4SalienceTensor`] back to `f32`, folding the inverse
/// per-channel scales back into the reconstructed weights.
pub fn dequantize_int4_salience(q: &Int4SalienceTensor) -> Vec<f32> {
    let mut out = dequantize_int4_packed(&q.packed, q.block_size.max(8));
    let in_features = q.channel_scales.len();
    if in_features == 0 {
        return out;
    }
    for (idx, val) in out.iter_mut().enumerate() {
        let s = q.channel_scales[idx % in_features] as f64;
        let inv = if s.is_finite() && s > 0.0 {
            1.0 / s
        } else {
            1.0
        };
        *val = ((*val as f64) * inv).clamp(f32::MIN as f64, f32::MAX as f64) as f32;
    }
    out
}

/// Compute cosine similarity between two equal-length slices.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let (dot, denom) = cosine_terms(a, b);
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

/// Signal-to-quantization-noise ratio in dB: ten times the base-10 logarithm
/// of the reference signal energy divided by the squared reconstruction error.
///
/// Returns `None` for empty or unequal-length slices, non-finite values,
/// zero reference energy (-infinity or undefined), or zero error (+infinity).
pub fn sqnr_db(a: &[f32], b: &[f32]) -> Option<f64> {
    let (signal_energy, error_energy) = error_energies(a, b)?;
    sqnr_from_energies(signal_energy, error_energy)
}

/// Root mean squared reconstruction error over equal-length slices.
///
/// Returns `None` for empty or unequal-length slices or non-finite values.
/// Equal finite slices have zero error, including when both are all zero.
pub fn rmse(a: &[f32], b: &[f32]) -> Option<f64> {
    let (_, error_energy) = error_energies(a, b)?;
    rmse_from_energy(error_energy, a.len())
}

fn error_energies(a: &[f32], b: &[f32]) -> Option<(f64, f64)> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut signal_energy = 0.0;
    let mut error_energy = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let x = x as f64;
        let error = x - y as f64;
        signal_energy += x * x;
        error_energy += error * error;
    }
    Some((signal_energy, error_energy))
}

// Shared by the slice functions and the streaming sweep, which already has
// accumulated energies and the total number of floating-point values.
pub(crate) fn sqnr_from_energies(signal_energy: f64, error_energy: f64) -> Option<f64> {
    if signal_energy.is_finite()
        && signal_energy > 0.0
        && error_energy.is_finite()
        && error_energy > 0.0
    {
        Some(10.0 * (signal_energy / error_energy).log10())
    } else {
        None
    }
}

pub(crate) fn rmse_from_energy(error_energy: f64, count: usize) -> Option<f64> {
    if count != 0 && error_energy.is_finite() && error_energy >= 0.0 {
        Some((error_energy / count as f64).sqrt())
    } else {
        None
    }
}

/// Compute maximum absolute difference between two equal-length slices.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).fold(0.0_f64, |acc, (&x, &y)| {
        acc.max((x as f64 - y as f64).abs())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_int8_parity_with_scalar() {
        let lengths = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 64, 131, 1024];
        for len in lengths {
            let weights: Vec<f32> = (0..len)
                .map(|i| ((i as f32) - (len as f32) * 0.5) * 0.0137)
                .collect();
            let shape = if len >= 4 && len % 4 == 0 {
                vec![4, len / 4]
            } else {
                vec![len]
            };

            for per_ch in [false, true] {
                let q = quantize_int8_symmetric(&weights, &shape, per_ch);
                let simd_out = dequantize_int8(&q, &shape);
                let scalar_out = dequantize_int8_scalar(&q, &shape);
                assert_eq!(simd_out.len(), scalar_out.len());
                for (idx, (&a, &b)) in simd_out.iter().zip(scalar_out.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-6,
                        "INT8 mismatch at len={len}, per_ch={per_ch}, idx={idx}: simd={a}, scalar={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_simd_int4_parity_with_scalar() {
        let lengths = [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130, 1024];
        for len in lengths {
            let weights: Vec<f32> = (0..len)
                .map(|i| ((i as f32) - (len as f32) * 0.5) * 0.0219)
                .collect();

            for block_size in [8, 16, 32, 33] {
                let q = quantize_int4_packed(&weights, block_size);
                let simd_out = dequantize_int4_packed(&q, block_size);
                let scalar_out = dequantize_int4_packed_scalar(&q, block_size);
                assert_eq!(simd_out.len(), scalar_out.len());
                for (idx, (&a, &b)) in simd_out.iter().zip(scalar_out.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-6,
                        "INT4 mismatch at len={len}, block={block_size}, idx={idx}: simd={a}, scalar={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_f8_e4m3_exhaustive_256_byte_roundtrip() {
        use crate::safetensors::{decode_f32, DType};

        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        let decoded = decode_f32(&DType::F8E4M3, "e4m3_all", &all_bytes).unwrap();
        let reencoded = quantize_f8_e4m3(&decoded);

        for byte in 0u8..=255u8 {
            let idx = usize::from(byte);
            assert_eq!(
                reencoded[idx], byte,
                "E4M3 round-trip mismatch for byte 0x{byte:02x} (decoded={})",
                decoded[idx]
            );
        }
    }

    #[test]
    fn test_f8_e5m2_exhaustive_256_byte_roundtrip() {
        use crate::safetensors::{decode_f32, DType};

        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        let decoded = decode_f32(&DType::F8E5M2, "e5m2_all", &all_bytes).unwrap();
        let reencoded = quantize_f8_e5m2(&decoded);

        for byte in 0u8..=255u8 {
            let idx = usize::from(byte);
            let exp = (byte >> 2) & 0x1F;
            let mant = byte & 0x03;
            if exp == 31 && mant != 0 {
                // Any NaN payload canonicalizes to quiet NaN preserving sign (0x7E / 0xFE).
                assert_eq!(
                    reencoded[idx],
                    (byte & 0x80) | 0x7E,
                    "E5M2 NaN mismatch for byte 0x{byte:02x}"
                );
                assert!(decoded[idx].is_nan());
            } else {
                assert_eq!(
                    reencoded[idx], byte,
                    "E5M2 round-trip mismatch for byte 0x{byte:02x} (decoded={})",
                    decoded[idx]
                );
            }
        }
    }

    #[test]
    fn test_f8_e4m3_edge_cases_and_saturation() {
        let inputs = [
            0.0_f32,
            -0.0_f32,
            2f32.powi(-11),                               // underflows to +0.0
            -2f32.powi(-11),                              // underflows to -0.0
            2f32.powi(-10), // exact tie between 0 (even) and 2^-9 -> +0.0
            f32::from_bits(2f32.powi(-10).to_bits() + 1), // smallest f32 > 2^-10 -> 0x01
            2f32.powi(-9),  // smallest subnormal -> 0x01
            7.0 * 2f32.powi(-9), // largest subnormal -> 0x07
            7.5 * 2f32.powi(-9), // subnormal-to-normal RNE carry -> 0x08 (2^-6)
            2f32.powi(-6),  // smallest normal -> 0x08
            1.0_f32,        // 0x38
            -2.0_f32,       // 0xC0
            448.0_f32,      // max finite -> 0x7E
            -448.0_f32,     // min finite -> 0xFE
            448.5_f32,      // saturates -> 0x7E
            1_000_000.0_f32, // saturates -> 0x7E
            -1_000_000.0_f32, // saturates -> 0xFE
            f32::INFINITY,  // saturates -> 0x7E
            f32::NEG_INFINITY, // saturates -> 0xFE
            f32::NAN.copysign(1.0), // +NaN -> 0x7F
            f32::NAN.copysign(-1.0), // -NaN -> 0xFF
        ];
        let expected = [
            0x00, 0x80, 0x00, 0x80, 0x00, 0x01, 0x01, 0x07, 0x08, 0x08, 0x38, 0xC0, 0x7E, 0xFE,
            0x7E, 0x7E, 0xFE, 0x7E, 0xFE, 0x7F, 0xFF,
        ];
        assert_eq!(quantize_f8_e4m3(&inputs), expected);
    }

    #[test]
    fn test_f8_e5m2_edge_cases_and_overflow_to_inf() {
        let inputs = [
            0.0_f32,
            -0.0_f32,
            2f32.powi(-18),                               // underflows to +0.0
            -2f32.powi(-18),                              // underflows to -0.0
            2f32.powi(-17), // exact tie between 0 (even) and 2^-16 -> +0.0
            f32::from_bits(2f32.powi(-17).to_bits() + 1), // > 2^-17 -> 0x01
            2f32.powi(-16), // smallest subnormal -> 0x01
            3.0 * 2f32.powi(-16), // largest subnormal -> 0x03
            3.5 * 2f32.powi(-16), // subnormal-to-normal RNE carry -> 0x04 (2^-14)
            2f32.powi(-14), // smallest normal -> 0x04
            1.0_f32,        // 0x3C
            -2.0_f32,       // 0xC0
            57344.0_f32,    // max finite -> 0x7B
            -57344.0_f32,   // min finite -> 0xFB
            61439.0_f32,    // below midpoint 61440 -> 0x7B
            61440.0_f32,    // midpoint rounds to even -> +Inf (0x7C)
            -61440.0_f32,   // midpoint rounds to even -> -Inf (0xFC)
            100_000.0_f32,  // overflow -> +Inf (0x7C)
            -100_000.0_f32, // overflow -> -Inf (0xFC)
            f32::INFINITY,  // +Inf -> 0x7C
            f32::NEG_INFINITY, // -Inf -> 0xFC
            f32::NAN.copysign(1.0), // +NaN -> 0x7E
            f32::NAN.copysign(-1.0), // -NaN -> 0xFE
        ];
        let expected = [
            0x00, 0x80, 0x00, 0x80, 0x00, 0x01, 0x01, 0x03, 0x04, 0x04, 0x3C, 0xC0, 0x7B, 0xFB,
            0x7B, 0x7C, 0xFC, 0x7C, 0xFC, 0x7C, 0xFC, 0x7E, 0xFE,
        ];
        assert_eq!(quantize_f8_e5m2(&inputs), expected);
    }

    #[test]
    fn test_stochastic_rounding_determinism_and_special_floats() {
        let weights = [
            0.0_f32,
            1.0,
            -1.0,
            0.1234567,
            -0.3333333,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];

        assert_eq!(
            quantize_fp16_bytes_stochastic(&weights, 42),
            quantize_fp16_bytes_stochastic(&weights, 42)
        );
        let i8_a = quantize_int8_symmetric_stochastic(&weights, &[2, 4], true, 42);
        let i8_b = quantize_int8_symmetric_stochastic(&weights, &[2, 4], true, 42);
        assert_eq!(i8_a.data, i8_b.data);
        assert_eq!(i8_a.scales, i8_b.scales);
        assert!(i8_a.per_channel);

        let i4_a = quantize_int4_packed_stochastic(&weights[..7], 4, 42);
        let i4_b = quantize_int4_packed_stochastic(&weights[..7], 4, 42);
        assert_eq!(i4_a.packed, i4_b.packed);
        assert_eq!(i4_a.scales, i4_b.scales);
        assert_eq!(i4_a.len, 7);

        let fp16_vals = dequantize_fp16_bytes(&quantize_fp16_bytes_stochastic(&weights, 99));
        assert!(fp16_vals.iter().all(|v| v.is_finite()));
        assert_eq!(fp16_vals[0], 0.0);
        assert_eq!(fp16_vals[1], 1.0);
        assert_eq!(fp16_vals[2], -1.0);
    }

    #[test]
    fn test_stochastic_rounding_is_unbiased_across_formats() {
        let n = 4096usize;
        // FP16: value midway between two adjacent representable f16 values (~1.0 + 2^-12).
        let target_fp16 = 1.0_f32 + 0.3 * 2.0_f32.powi(-10);
        let fp16_in = vec![target_fp16; n];
        let fp16_out = dequantize_fp16_bytes(&quantize_fp16_bytes_stochastic(&fp16_in, 7));
        let fp16_mean = fp16_out.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
        assert!(
            (fp16_mean - target_fp16 as f64).abs() < 5e-5,
            "FP16 stochastic mean {fp16_mean} drifted from {target_fp16}"
        );
        // Nearest-even would collapse every sample to a single value, whereas stochastic mixes both.
        assert!(fp16_out.iter().any(|&v| v < target_fp16));
        assert!(fp16_out.iter().any(|&v| v > target_fp16));

        // INT8: anchor max_abs = 1.0 so scale = 1/127, test negative fractional value.
        let target_neg = -0.3712_f32;
        let mut i8_in = vec![target_neg; n];
        i8_in[0] = 1.0;
        let q8 = quantize_int8_symmetric_stochastic(&i8_in, &[n], false, 13);
        let r8 = dequantize_int8(&q8, &[n]);
        let i8_mean = r8[1..].iter().map(|&v| v as f64).sum::<f64>() / ((n - 1) as f64);
        assert!(
            (i8_mean - target_neg as f64).abs() < 5e-4,
            "INT8 stochastic mean {i8_mean} drifted from {target_neg}"
        );

        // INT4: single block covering all samples, anchor max_abs = 1.0 so scale = 1/7.
        let target_i4 = 0.25_f32;
        let mut i4_in = vec![target_i4; n];
        i4_in[0] = 1.0;
        let q4 = quantize_int4_packed_stochastic(&i4_in, n, 29);
        let r4 = dequantize_int4_packed(&q4, n);
        let i4_mean = r4[1..].iter().map(|&v| v as f64).sum::<f64>() / ((n - 1) as f64);
        assert!(
            (i4_mean - target_i4 as f64).abs() < 5e-3,
            "INT4 stochastic mean {i4_mean} drifted from {target_i4}"
        );
    }

    #[test]
    fn test_int4_salience_uniform_matches_unweighted_int4() {
        let weights: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.03125).collect();
        let shape = [4, 16];
        let imp = vec![3.5_f32; 16];

        let q_sal = quantize_int4_salience(&weights, &shape, 16, &imp).unwrap();
        let q_base = quantize_int4_packed(&weights, 16);

        assert_eq!(q_sal.packed.packed, q_base.packed);
        assert_eq!(q_sal.packed.scales, q_base.scales);
        assert!(q_sal.channel_scales.iter().all(|&s| (s - 1.0).abs() < 1e-6));
        assert_eq!(
            dequantize_int4_salience(&q_sal),
            dequantize_int4_packed(&q_base, 16)
        );
    }

    #[test]
    fn test_int4_salience_degenerate_dequant_scales_are_safe() {
        let weights = [0.25_f32; 8];
        let mut q = quantize_int4_salience(&weights, &[1, 8], 8, &[1.0; 8]).unwrap();
        q.channel_scales = vec![
            0.0,
            -2.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0,
            2.0,
            0.5,
        ];
        let out = dequantize_int4_salience(&q);
        assert_eq!(out.len(), weights.len());
        assert!(out.iter().all(|v| v.is_finite()));

        q.channel_scales.clear();
        let out_empty = dequantize_int4_salience(&q);
        assert_eq!(out_empty.len(), weights.len());
        assert!(out_empty.iter().all(|v| v.is_finite()));
    }
}
