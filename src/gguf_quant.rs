use half::f16;

const BLOCK_SIZE: usize = 32;

fn validate_weights(weights: &[f32]) -> Result<(), String> {
    if weights.is_empty() || !weights.chunks_exact(BLOCK_SIZE).remainder().is_empty() {
        return Err("Weights must contain complete blocks of 32 values".into());
    }

    if weights.iter().any(|value| !value.is_finite()) {
        return Err("Weights must contain only finite values".into());
    }

    Ok(())
}

fn encode_scale(scale: f32, nonzero: bool) -> Result<[u8; 2], String> {
    let encoded = f16::from_f32(scale);

    if !encoded.is_finite() || (nonzero && encoded.to_f32() == 0.0) {
        return Err("Quantization scale cannot be represented as FP16".into());
    }

    Ok(encoded.to_le_bytes())
}

/// Encode complete GGML Q4_0 blocks: FP16 scale and 16 packed bytes.
pub fn quantize_q4_0(weights: &[f32]) -> Result<Vec<u8>, String> {
    validate_weights(weights)?;

    let mut output = Vec::with_capacity(weights.len() / BLOCK_SIZE * 18);

    for block in weights.chunks_exact(BLOCK_SIZE) {
        let mut extreme = 0.0_f32;

        for &value in block {
            if value.abs() > extreme.abs() {
                extreme = value;
            }
        }

        let scale = extreme / -8.0;
        output.extend_from_slice(&encode_scale(scale, extreme != 0.0)?);

        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        for index in 0..16 {
            let low = (block[index] * inverse + 8.5).clamp(0.0, 15.0) as u8;
            let high = (block[index + 16] * inverse + 8.5).clamp(0.0, 15.0) as u8;

            output.push(low | (high << 4));
        }
    }

    Ok(output)
}

/// Encode complete GGML Q4_1 blocks (type ID 3): FP16 scale `d`, FP16 min `m`,
/// and 16 packed bytes (low nibbles = first 16 values, high nibbles = last 16).
///
/// Matches GGML [`quantize_row_q4_1_ref`](https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c#L147-L184)
/// (`llama.cpp` commit `1eaa3059aaa0c7d61c950bf6a35657cec2582816`) for rounding and
/// nibble packing on representable inputs, computing quantized nibbles from the
/// original `f32` `d` and `min`. Unlike GGML's reference (which converts directly
/// to FP16), this encoder rejects non-finite inputs, non-finite FP16 `d` or `m`,
/// nonconstant blocks (`max != min`) whose `d` underflows to zero in `f32` or
/// FP16, and nonzero constant blocks whose `m` rounds to FP16 zero; for blocks
/// with a valid nonzero `d`, ordinary FP16 rounding of `m` to zero is allowed.
pub fn quantize_q4_1(weights: &[f32]) -> Result<Vec<u8>, String> {
    validate_weights(weights)?;

    let mut output = Vec::with_capacity(weights.len() / BLOCK_SIZE * 20);

    for block in weights.chunks_exact(BLOCK_SIZE) {
        let mut min = block[0];
        let mut max = block[0];

        for &value in &block[1..] {
            if value < min {
                min = value;
            }
            if value > max {
                max = value;
            }
        }

        let nonconstant = max != min;
        let scale = (max - min) / 15.0;

        output.extend_from_slice(&encode_scale(scale, nonconstant)?);
        output.extend_from_slice(&encode_scale(min, !nonconstant && min != 0.0)?);

        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        for index in 0..16 {
            let low = ((block[index] - min) * inverse + 0.5).clamp(0.0, 15.0) as u8;
            let high = ((block[index + 16] - min) * inverse + 0.5).clamp(0.0, 15.0) as u8;

            output.push(low | (high << 4));
        }
    }

    Ok(output)
}

/// Encode complete GGML Q5_0 blocks (type ID 6): FP16 scale `d`, `u32` of high
/// bits `qh`, and 16 packed bytes of low nibbles. Bit `i` of `qh` is the fifth bit
/// of value `i`.
///
/// Follows GGML [`quantize_row_q5_0_ref`](https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c)
/// (`llama.cpp` commit `1eaa3059aaa0c7d61c950bf6a35657cec2582816`). Invalid inputs
/// and unrepresentable scales are rejected, as in [`quantize_q4_0`].
pub fn quantize_q5_0(weights: &[f32]) -> Result<Vec<u8>, String> {
    validate_weights(weights)?;

    let mut output = Vec::with_capacity(weights.len() / BLOCK_SIZE * 22);

    for block in weights.chunks_exact(BLOCK_SIZE) {
        let mut extreme = 0.0_f32;

        for &value in block {
            if value.abs() > extreme.abs() {
                extreme = value;
            }
        }

        let scale = extreme / -16.0;
        output.extend_from_slice(&encode_scale(scale, extreme != 0.0)?);

        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        let mut high_bits = 0_u32;
        let mut nibbles = [0_u8; 16];

        for index in 0..16 {
            let low = (block[index] * inverse + 16.5).clamp(0.0, 31.0) as u8;
            let high = (block[index + 16] * inverse + 16.5).clamp(0.0, 31.0) as u8;

            nibbles[index] = (low & 0x0F) | (high << 4);
            high_bits |= u32::from(low >> 4) << index;
            high_bits |= u32::from(high >> 4) << (index + 16);
        }

        output.extend_from_slice(&high_bits.to_le_bytes());
        output.extend_from_slice(&nibbles);
    }

    Ok(output)
}

/// Encode complete GGML Q8_0 blocks: FP16 scale and 32 signed bytes.
pub fn quantize_q8_0(weights: &[f32]) -> Result<Vec<u8>, String> {
    validate_weights(weights)?;

    let mut output = Vec::with_capacity(weights.len() / BLOCK_SIZE * 34);

    for block in weights.chunks_exact(BLOCK_SIZE) {
        let maximum = block
            .iter()
            .fold(0.0_f32, |max, value| max.max(value.abs()));

        let scale = maximum / 127.0;
        output.extend_from_slice(&encode_scale(scale, maximum != 0.0)?);

        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        for &value in block {
            let quantized = (value * inverse).round().clamp(-127.0, 127.0) as i8;
            output.push(quantized as u8);
        }
    }

    Ok(output)
}

/// Encode complete GGML Q8_1 blocks (type ID 9): FP16 scale `d`, FP16 weighted
/// sum `s = sum(qs) * d`, and 32 signed `i8` values.
///
/// In GGML/llama.cpp, Q8_1 is primarily an intermediate activation format for
/// quantized dot products (not a standard stored model weight type). This
/// encoder matches [`quantize_row_q8_1_ref`](https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c#L299-L333)
/// (`llama.cpp` commit `1eaa3059aaa0c7d61c950bf6a35657cec2582816`), computing `s`
/// with the original `f32` scale rather than the FP16-rounded scale. Unlike
/// GGML's reference, it rejects non-finite inputs, blocks with `amax != 0.0`
/// whose `d` underflows to zero in `f32` or FP16, and non-finite FP16
/// representations of `d` or `s` (including when `d` fits in FP16 but `s`
/// overflows). Legitimate zero sums and ordinary FP16 rounding of `s` to zero
/// are permitted.
pub fn quantize_q8_1(weights: &[f32]) -> Result<Vec<u8>, String> {
    validate_weights(weights)?;

    let mut output = Vec::with_capacity(weights.len() / BLOCK_SIZE * 36);

    for block in weights.chunks_exact(BLOCK_SIZE) {
        let maximum = block
            .iter()
            .fold(0.0_f32, |max, value| max.max(value.abs()));

        let scale = maximum / 127.0;
        let encoded_scale = encode_scale(scale, maximum != 0.0)?;

        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        let mut quants = [0_u8; BLOCK_SIZE];
        let mut sum = 0_i32;

        for (slot, &value) in quants.iter_mut().zip(block) {
            let quantized = (value * inverse).round().clamp(-127.0, 127.0) as i8;
            sum += i32::from(quantized);
            *slot = quantized as u8;
        }

        let weighted_sum = (sum as f32) * scale;
        let encoded_sum = encode_scale(weighted_sum, false)?;

        output.extend_from_slice(&encoded_scale);
        output.extend_from_slice(&encoded_sum);
        output.extend_from_slice(&quants);
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_known_block() {
        let mut weights = [0.0_f32; 32];
        weights[0] = -8.0;
        weights[1] = 3.0;
        weights[16] = 7.0;
        weights[17] = -2.0;

        let bytes = quantize_q4_0(&weights).unwrap();

        assert_eq!(bytes.len(), 18);
        assert_eq!(&bytes[..2], &[0x00, 0x3c]);
        assert_eq!(bytes[2], 0xf0);
        assert_eq!(bytes[3], 0x6b);
        assert_eq!(&bytes[4..], &[0x88; 14]);
    }

    #[test]
    fn q5_0_reference_blocks() {
        // Expected bytes from compiling the logic of GGML `quantize_row_q5_0_ref`:
        // https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c
        // The first extreme is -16, so d = 1.0 and the later +16 clamps to 31.
        let mut known = [0.0_f32; 32];
        known[0] = -16.0;
        known[1] = 15.0;
        known[2] = 1.0;
        known[3] = -1.0;
        known[16] = 16.0;
        known[17] = -0.5;
        known[18] = 0.49;
        known[19] = 0.5;
        known[31] = -15.0;

        assert_eq!(
            quantize_q5_0(&known).unwrap(),
            vec![
                0x00, 0x3c, 0xf6, 0xff, 0xff, 0x7f, 0xf0, 0x0f, 0x01, 0x1f, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10
            ]
        );

        // Two blocks: 10.0 + i * 0.25, then -12.0 + (i - 32) * 0.5.
        let multi: Vec<f32> = (0..64)
            .map(|i| {
                if i < 32 {
                    10.0 + i as f32 * 0.25
                } else {
                    -12.0 + (i - 32) as f32 * 0.5
                }
            })
            .collect();
        assert_eq!(
            quantize_q5_0(&multi).unwrap(),
            vec![
                0x70, 0xbc, 0x00, 0x00, 0x00, 0x00, 0x37, 0x37, 0x37, 0x36, 0x26, 0x26, 0x26, 0x25,
                0x25, 0x15, 0x15, 0x15, 0x14, 0x04, 0x04, 0x04, 0x00, 0x3a, 0x00, 0x00, 0x00, 0xff,
                0xb0, 0xb1, 0xc1, 0xd2, 0xd3, 0xe3, 0xf4, 0xf5, 0x05, 0x16, 0x17, 0x27, 0x38, 0x39,
                0x49, 0x5a
            ]
        );
    }

    #[test]
    fn q8_0_known_block() {
        let mut weights = [0.0_f32; 32];
        weights[0] = 127.0;
        weights[1] = -127.0;
        weights[2] = -1.0;

        let bytes = quantize_q8_0(&weights).unwrap();

        assert_eq!(bytes.len(), 34);
        assert_eq!(&bytes[..2], &[0x00, 0x3c]);
        assert_eq!(&bytes[2..5], &[127, 129, 255]);
        assert_eq!(&bytes[5..], &[0; 29]);
    }

    #[test]
    fn q4_1_reference_blocks() {
        // Expected bytes generated by compiling GGML `quantize_row_q4_1_ref` from:
        // https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c#L147-L184
        // Asymmetric block: min = -4.0, max = 26.0 -> d = 2.0 (0x4000), m = -4.0 (0xc400).
        let mut asym = [-4.0_f32; 32];
        asym[0] = -4.0; // nibble 0
        asym[1] = 2.0; // nibble 3
        asym[2] = 3.0; // 3.5 + 0.5 -> nibble 4
        asym[16] = 26.0; // nibble 15
        asym[17] = 15.0; // 9.5 + 0.5 -> nibble 10
        asym[18] = -1.1; // 1.45 + 0.5 -> nibble 1

        let bytes = quantize_q4_1(&asym).unwrap();
        assert_eq!(bytes.len(), 20);
        assert_eq!(
            bytes,
            vec![
                0x00, 0x40, 0x00, 0xc4, 0xf0, 0xa3, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00
            ]
        );

        // Positive-only block: [10.0, 11.0, ..., 25.0] repeated -> d = 1.0, m = 10.0.
        let pos: Vec<f32> = (0..32).map(|i| 10.0 + (i % 16) as f32).collect();
        assert_eq!(
            quantize_q4_1(&pos).unwrap(),
            vec![
                0x00, 0x3c, 0x00, 0x49, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
                0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff
            ]
        );

        // Negative-only block: [-25.0, -24.0, ..., -10.0] repeated -> d = 1.0, m = -25.0.
        let neg: Vec<f32> = (0..32).map(|i| -25.0 + (i % 16) as f32).collect();
        assert_eq!(
            quantize_q4_1(&neg).unwrap(),
            vec![
                0x00, 0x3c, 0x40, 0xce, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
                0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff
            ]
        );
    }

    #[test]
    fn q8_1_reference_blocks() {
        // Expected bytes generated by compiling GGML `quantize_row_q8_1_ref` from:
        // https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c#L299-L333
        // amax = 127.0 -> d = 1.0 (0x3c00), qs = [127, -127, -2, 3, ..., 10, ...],
        // sum = 11 -> s = 11.0 (0x4980).
        let mut known = [0.0_f32; 32];
        known[0] = 127.0;
        known[1] = -127.0;
        known[2] = -1.5; // round(-1.5) = -2 (half away from zero)
        known[3] = 2.5; // round(2.5) = 3 (half away from zero)
        known[16] = 10.0;

        let bytes = quantize_q8_1(&known).unwrap();
        assert_eq!(bytes.len(), 36);
        assert_eq!(
            bytes,
            vec![
                0x00, 0x3c, 0x80, 0x49, 0x7f, 0x81, 0xfe, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
            ]
        );

        // Divergence fixture proving `s` uses original f32 `d`, not FP16-rounded `d`:
        // d_f16 = 0x213e (1.02386475e-2), sum = 127 ->
        // f16(127 * d_f32) = 0x3d33, whereas f16(127 * d_f16) = 0x3d34.
        let mut div = [0.0_f32; 32];
        div[0] = 1.3;
        let div_bytes = quantize_q8_1(&div).unwrap();
        assert_eq!(&div_bytes[..4], &[0x3e, 0x21, 0x33, 0x3d]);
        assert_eq!(div_bytes[4], 127);
        assert_eq!(&div_bytes[5..], &[0; 31]);

        // Legitimate zero weighted sum while scale is nonzero.
        let mut zero_sum = [0.0_f32; 32];
        zero_sum[0] = 10.0;
        zero_sum[1] = -10.0;
        zero_sum[16] = 3.0;
        zero_sum[17] = -3.0;
        assert_eq!(
            quantize_q8_1(&zero_sum).unwrap(),
            vec![
                0x0a, 0x2d, 0x00, 0x00, 0x7f, 0x81, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x26, 0xda, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
            ]
        );
    }

    #[test]
    fn zero_blocks() {
        let weights = [0.0; 32];

        let q4 = quantize_q4_0(&weights).unwrap();
        let q4_1 = quantize_q4_1(&weights).unwrap();
        let q5 = quantize_q5_0(&weights).unwrap();
        let q8 = quantize_q8_0(&weights).unwrap();
        let q8_1 = quantize_q8_1(&weights).unwrap();

        // Every value is stored as 16: high bits all set, low nibbles zero.
        assert_eq!(f16::from_le_bytes([q5[0], q5[1]]).to_f32(), 0.0);
        assert_eq!(&q5[2..6], &[0xff; 4]);
        assert_eq!(&q5[6..], &[0; 16]);
        assert_eq!(f16::from_le_bytes([q4[0], q4[1]]).to_f32(), 0.0);
        assert_eq!(&q4[2..], &[0x88; 16]);
        assert_eq!(q4_1, vec![0; 20]);
        assert_eq!(q8, vec![0; 34]);
        assert_eq!(q8_1, vec![0; 36]);
    }

    #[test]
    fn constant_blocks_q4_1_and_q8_1() {
        let weights = [3.5_f32; 32];

        let q4_1 = quantize_q4_1(&weights).unwrap();
        assert_eq!(f16::from_le_bytes([q4_1[0], q4_1[1]]).to_f32(), 0.0);
        assert_eq!(f16::from_le_bytes([q4_1[2], q4_1[3]]).to_f32(), 3.5);
        assert_eq!(&q4_1[4..], &[0x00; 16]);

        let q8_1 = quantize_q8_1(&weights).unwrap();
        assert_eq!(
            f16::from_le_bytes([q8_1[0], q8_1[1]]).to_bits(),
            f16::from_f32(3.5 / 127.0).to_bits()
        );
        assert_eq!(f16::from_le_bytes([q8_1[2], q8_1[3]]).to_f32(), 32.0 * 3.5);
        assert_eq!(&q8_1[4..], &[127_u8; 32]);

        let neg_q8_1 = quantize_q8_1(&[-3.5_f32; 32]).unwrap();
        assert_eq!(
            f16::from_le_bytes([neg_q8_1[2], neg_q8_1[3]]).to_f32(),
            -32.0 * 3.5
        );
        assert_eq!(&neg_q8_1[4..], &[(-127_i8) as u8; 32]);
    }

    #[test]
    fn multiple_blocks() {
        let mut weights = vec![1.0_f32; 64];
        for (i, w) in weights.iter_mut().enumerate().take(32) {
            *w = 10.0 + i as f32 * 0.25;
        }
        for (i, w) in weights.iter_mut().enumerate().skip(32) {
            *w = -12.0 + (i - 32) as f32 * 0.5;
        }

        assert_eq!(quantize_q4_0(&weights).unwrap().len(), 36);
        assert_eq!(quantize_q8_0(&weights).unwrap().len(), 68);

        // Expected bytes generated by compiling GGML `quantize_row_q4_1_ref` /
        // `quantize_row_q8_1_ref` from:
        // https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c#L147-L333
        assert_eq!(
            quantize_q4_1(&weights).unwrap(),
            vec![
                0x22, 0x38, 0x00, 0x49, 0x80, 0x80, 0x91, 0x91, 0xa2, 0xa2, 0xb3, 0xb3, 0xc4, 0xc4,
                0xd5, 0xd5, 0xe6, 0xe6, 0xf7, 0xf7, 0x22, 0x3c, 0x00, 0xca, 0x80, 0x80, 0x91, 0x91,
                0xa2, 0xa2, 0xb3, 0xb3, 0xc4, 0xc4, 0xd5, 0xd5, 0xe6, 0xe6, 0xf7, 0xf7
            ]
        );
        assert_eq!(
            quantize_q8_1(&weights).unwrap(),
            vec![
                0x79, 0x30, 0xf0, 0x5e, 0x48, 0x49, 0x4b, 0x4d, 0x4f, 0x50, 0x52, 0x54, 0x56, 0x58,
                0x59, 0x5b, 0x5d, 0x5f, 0x61, 0x62, 0x64, 0x66, 0x68, 0x6a, 0x6b, 0x6d, 0x6f, 0x71,
                0x72, 0x74, 0x76, 0x78, 0x7a, 0x7b, 0x7d, 0x7f, 0x0c, 0x2e, 0x41, 0xd8, 0x81, 0x86,
                0x8c, 0x91, 0x96, 0x9b, 0xa1, 0xa6, 0xab, 0xb1, 0xb6, 0xbb, 0xc0, 0xc6, 0xcb, 0xd0,
                0xd6, 0xdb, 0xe0, 0xe6, 0xeb, 0xf0, 0xf5, 0xfb, 0x00, 0x05, 0x0b, 0x10, 0x15, 0x1a,
                0x20, 0x25
            ]
        );
    }

    #[test]
    fn q4_1_and_q8_1_fp16_validation_policies() {
        // Nonconstant Q4_1 block with valid nonzero scale allows tiny min rounding to FP16 0.0.
        let mut tiny_min = [15.0 + 1e-20_f32; 32];
        tiny_min[0] = 1e-20;
        let q4_tiny_min = quantize_q4_1(&tiny_min).unwrap();
        assert_eq!(
            f16::from_le_bytes([q4_tiny_min[0], q4_tiny_min[1]]).to_f32(),
            1.0
        );
        assert_eq!(
            f16::from_le_bytes([q4_tiny_min[2], q4_tiny_min[3]]).to_f32(),
            0.0
        );

        // Nonzero constant Q4_1 block whose min underflows to FP16 0.0 is rejected.
        assert!(quantize_q4_1(&[1e-20_f32; 32]).is_err());

        // Nonconstant Q4_1 block whose scale underflows in FP16 or f32 is rejected.
        let mut fp16_underflow = [0.0_f32; 32];
        fp16_underflow[31] = 1e-7;
        assert!(quantize_q4_1(&fp16_underflow).is_err());

        let mut f32_underflow = [f32::from_bits(1); 32];
        f32_underflow[31] = f32::from_bits(2);
        assert!(quantize_q4_1(&f32_underflow).is_err());

        // Wide Q4_1 range where max - min overflows f32 is rejected.
        let mut wide = [0.0_f32; 32];
        wide[0] = -f32::MAX;
        wide[31] = f32::MAX;
        assert!(quantize_q4_1(&wide).is_err());

        // Q8_1 block where scale d = 5000 / 127 (~39.37) fits in FP16,
        // but weighted sum s = 4064 * d (160000.0) overflows FP16 (> 65504.0).
        let huge_sum = [5000.0_f32; 32];
        assert!(f16::from_f32(5000.0 / 127.0).is_finite());
        assert!(quantize_q8_1(&huge_sum).is_err());

        // Q8_1 block with amax != 0 where scale underflows in FP16 or f32 is rejected.
        let mut q8_underflow = [0.0_f32; 32];
        q8_underflow[0] = 1e-6;
        assert!(quantize_q8_1(&q8_underflow).is_err());
        let mut q8_f32_underflow = [0.0_f32; 32];
        q8_f32_underflow[0] = f32::from_bits(1);
        assert!(quantize_q8_1(&q8_f32_underflow).is_err());
    }

    #[test]
    fn invalid_inputs() {
        for weights in [
            vec![],
            vec![1.0; 31],
            vec![1.0; 33],
            vec![f32::NAN; 32],
            vec![f32::INFINITY; 32],
            vec![f32::NEG_INFINITY; 32],
            vec![f32::MAX; 32],
            vec![f32::MIN_POSITIVE; 32],
        ] {
            assert!(quantize_q4_0(&weights).is_err());
            assert!(quantize_q4_1(&weights).is_err());
            assert!(quantize_q5_0(&weights).is_err());
            assert!(quantize_q8_0(&weights).is_err());
            assert!(quantize_q8_1(&weights).is_err());
        }
    }
}
