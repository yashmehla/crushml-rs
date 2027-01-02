//! Build a tiny ONNX model in memory and quantize it to FP16 and INT8.
//!
//! ```text
//! cargo run --example onnx_quantize
//! ```

use crushml::onnx::{quantize_model, read_initializers, read_weights, Precision, FLOAT};

// ONNX files use the protobuf format. These helpers write its fields.
fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn number(out: &mut Vec<u8>, field: u64, value: u64) {
    varint(out, field << 3);
    varint(out, value);
}

fn bytes(out: &mut Vec<u8>, field: u64, value: &[u8]) {
    varint(out, field << 3 | 2);
    varint(out, value.len() as u64);
    out.extend_from_slice(value);
}

/// A model holding one 2x4 weight tensor named `weight`.
fn tiny_model(weights: &[f32; 8]) -> Vec<u8> {
    let raw: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();

    let mut tensor = Vec::new();
    number(&mut tensor, 1, 2); // dims: 2 rows
    number(&mut tensor, 1, 4); // dims: 4 columns
    number(&mut tensor, 2, FLOAT as u64); // data_type
    bytes(&mut tensor, 8, b"weight"); // name
    bytes(&mut tensor, 9, &raw); // raw_data

    let mut graph = Vec::new();
    bytes(&mut graph, 5, &tensor); // initializer

    let mut opset = Vec::new();
    number(&mut opset, 2, 13); // version

    let mut model = Vec::new();
    number(&mut model, 1, 8); // ir_version
    bytes(&mut model, 7, &graph);
    bytes(&mut model, 8, &opset); // opset_import
    model
}

fn main() -> Result<(), String> {
    let weights = [-1.0, -0.75, -0.5, -0.1, 0.1, 0.33, 0.66, 1.0];
    let model = tiny_model(&weights);

    let count: usize = read_initializers(&model)?
        .iter()
        .filter(|t| t.quantizable)
        .map(|t| t.dims.iter().product::<usize>())
        .sum();
    assert_eq!(count, weights.len());
    println!("Original: {count} weights, {} bytes", model.len());

    for (label, precision) in [
        ("FP16", Precision::Fp16),
        ("INT8 QDQ", Precision::Int8Tensor),
    ] {
        let quantized = quantize_model(&model, precision)?;
        let decoded = read_weights(&quantized)?;
        let values = decoded.get("weight").ok_or("weight is missing")?;
        assert_eq!(values.len(), weights.len());

        let max_error = weights
            .iter()
            .zip(values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_error <= 0.01, "{label} error {max_error} is too high");

        // This model is so small that the added nodes outweigh the bytes saved.
        println!(
            "{label}: {} weights, {} bytes, max error {max_error:.6}",
            values.len(),
            quantized.len()
        );
    }
    Ok(())
}
