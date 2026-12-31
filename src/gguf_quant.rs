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
    fn zero_blocks() {
        let weights = [0.0; 32];

        let q4 = quantize_q4_0(&weights).unwrap();
        let q8 = quantize_q8_0(&weights).unwrap();

        assert_eq!(f16::from_le_bytes([q4[0], q4[1]]).to_f32(), 0.0);
        assert_eq!(&q4[2..], &[0x88; 16]);
        assert_eq!(q8, vec![0; 34]);
    }

    #[test]
    fn multiple_blocks() {
        let weights = [1.0; 64];

        assert_eq!(quantize_q4_0(&weights).unwrap().len(), 36);
        assert_eq!(quantize_q8_0(&weights).unwrap().len(), 68);
    }

    #[test]
    fn invalid_inputs() {
        for weights in [
            vec![],
            vec![1.0; 31],
            vec![f32::NAN; 32],
            vec![f32::INFINITY; 32],
            vec![f32::MAX; 32],
            vec![f32::MIN_POSITIVE; 32],
        ] {
            assert!(quantize_q4_0(&weights).is_err());
            assert!(quantize_q8_0(&weights).is_err());
        }
    }
}
