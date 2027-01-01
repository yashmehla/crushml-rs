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
}
