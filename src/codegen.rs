//! Ready-to-deploy Rust, Python and TypeScript inference snippet generators.

/// Generate a minimal zero-bloat Rust loader snippet for the quantized `.safetensors` bundle.
pub fn generate_rust_snippet(artifact_filename: &str, variant: &str) -> String {
    format!(
        r#"//! Drop-in Rust loader for `{artifact_filename}` ({variant})
use crushml::safetensors::read_safetensors;
use std::path::Path;

fn main() -> Result<(), String> {{
    let tensors = read_safetensors(Path::new("{artifact_filename}"))?;
    println!("Loaded {{}} tensors from {artifact_filename}", tensors.len());
    for t in &tensors {{
        println!("  - {{}} [{{:?}}] shape={{:?}}", t.name, t.dtype, t.shape);
    }}
    Ok(())
}}
"#
    )
}

/// Generate a Rust snippet that lists the weights of an `.onnx` model.
pub fn generate_onnx_rust_snippet(artifact_filename: &str, variant: &str) -> String {
    format!(
        r#"//! Rust weight reader for `{artifact_filename}` ({variant})
use crushml::onnx::{{read_initializers, read_model_file}};
use std::path::Path;

fn main() -> Result<(), String> {{
    let model = read_model_file(Path::new("{artifact_filename}"))?;
    for t in read_initializers(&model)? {{
        println!("{{}} [type {{}}] shape={{:?}}", t.name, t.data_type, t.dims);
    }}
    Ok(())
}}
"#
    )
}

/// Load a local `.onnx` artifact with ONNX Runtime.
pub fn generate_onnx_python_snippet(artifact_filename: &str) -> String {
    format!(
        r#"# pip install onnxruntime
import onnxruntime as ort

session = ort.InferenceSession("{artifact_filename}")
for tensor in session.get_inputs():
    print(tensor.name, tensor.type, tensor.shape)
"#
    )
}

/// Generate a browser / Next.js inference snippet using `onnxruntime-web` (WebGPU + WASM fallback).
pub fn generate_ts_web_snippet(artifact_filename: &str, input_shape: &[usize]) -> String {
    let dims = input_shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let total: usize = input_shape.iter().copied().map(|d| d.max(1)).product();
    ts_loader(artifact_filename, &dims, &format!("length = {total}"))
}

/// Saved reports have no input shape. Accept a flat, single-sample input.
pub fn generate_ts_bundle_snippet(model_filename: &str) -> String {
    ts_loader(model_filename, "1, features.length", "one sample")
}

fn ts_loader(artifact_filename: &str, dims: &str, shape_note: &str) -> String {
    format!(
        r#"// Drop-in Next.js / Browser inference (WebGPU with WASM fallback)
// npm install onnxruntime-web
import * as ort from "onnxruntime-web";

let sessionPromise: Promise<ort.InferenceSession> | null = null;

export async function getSession(modelUrl = "/{artifact_filename}") {{
  if (!sessionPromise) {{
    sessionPromise = ort.InferenceSession.create(modelUrl, {{
      executionProviders: ["webgpu", "wasm"],
    }});
  }}
  return sessionPromise;
}}

export async function predict(features: Float32Array) {{
  const session = await getSession();
  const inputName = session.inputNames[0];
  const tensor = new ort.Tensor("float32", features, [{dims}]); // {shape_note}
  const results = await session.run({{ [inputName]: tensor }});
  return results[session.outputNames[0]].data as Float32Array;
}}
"#
    )
}

/// Load a local safetensors artifact without running the quantizer.
pub fn generate_python_snippet(artifact_filename: &str) -> String {
    format!(
        r#"# pip install safetensors numpy
from safetensors.numpy import load_file

tensors = load_file("{artifact_filename}")
for name, array in tensors.items():
    print(name, array.dtype, array.shape)
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loaders_target_the_selected_model() {
        let rust = generate_rust_snippet("model_fp16.safetensors", "fp16");
        assert!(rust.contains(r#"Path::new("model_fp16.safetensors")"#));
        let python = generate_python_snippet("model_fp16.safetensors");
        assert!(python.contains(r#"load_file("model_fp16.safetensors")"#));
        let ts = generate_ts_bundle_snippet("model_fp16.onnx");
        assert!(ts.contains("/model_fp16.onnx"));
        assert!(ts.contains("[1, features.length]"));
        assert!(generate_ts_web_snippet("model.onnx", &[1, 8]).contains("[1, 8]"));
    }
}
