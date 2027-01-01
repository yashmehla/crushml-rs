//! Run the built-in demo sweep through the library API, without the CLI binary.
//!
//! ```text
//! cargo run --example demo_sweep
//! ```
//!
//! Artifacts and reports are written under `.crushml/` in the current directory.

use crushml::{run_crush, CrushConfig};

fn main() -> Result<(), String> {
    let result = run_crush(&CrushConfig {
        demo: true,
        ..Default::default()
    })?;

    println!(
        "{}: {} tensors, {} parameters",
        result.source_model, result.tensor_count, result.total_params
    );
    println!(
        "{:<18} {:>10} {:>10} {:>10}",
        "variant", "size (KB)", "cosine", "p50 (ms)"
    );
    for v in &result.variants {
        println!(
            "{:<18} {:>10.2} {:>10.6} {:>10.3}",
            v.variant, v.size_kb, v.cosine_sim, v.p50_ms
        );
    }
    println!(
        "Recommended: {} ({:.2}x smaller)",
        result.recommended_variant, result.compression_ratio
    );
    println!("Best artifact: {}", result.best_artifact_path);
    Ok(())
}
