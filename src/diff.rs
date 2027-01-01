//! Compare checkpoint tensors by name, independent of file order.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;

use crate::quantize::{cosine_terms, max_abs_diff};
use crate::safetensors::{read_safetensors, TensorData};

/// One row of a checkpoint diff. Byte deltas are candidate minus baseline.
#[derive(Debug, Serialize)]
pub struct TensorDiff {
    pub name: String,
    pub status: &'static str,
    pub baseline_dtype: Option<&'static str>,
    pub candidate_dtype: Option<&'static str>,
    pub dtype_changed: Option<bool>,
    pub size_delta_bytes: i64,
    pub cosine_similarity: Option<f64>,
    pub max_abs_diff: Option<f64>,
    pub reason: Option<&'static str>,
}

/// Match a tensor name against a pattern where `*` matches any (possibly
/// empty) run of characters. No other wildcards are special.
pub fn wildcard_match(name: &str, pattern: &str) -> bool {
    let (name, pattern): (Vec<char>, Vec<char>) =
        (name.chars().collect(), pattern.chars().collect());
    let (mut ni, mut pi) = (0, 0);
    let (mut star, mut retry) = (None, 0);
    while ni < name.len() {
        if pi < pattern.len() && pattern[pi] == '*' {
            star = Some(pi);
            retry = ni;
            pi += 1;
        } else if pi < pattern.len() && pattern[pi] == name[ni] {
            ni += 1;
            pi += 1;
        } else if let Some(star_idx) = star {
            pi = star_idx + 1;
            retry += 1;
            ni = retry;
        } else {
            return false;
        }
    }
    while pi < pattern.len() && pattern[pi] == '*' {
        pi += 1;
    }
    pi == pattern.len()
}

/// Whether `name` passes the include/exclude wildcard filters. An empty
/// include list keeps every name, then excludes are applied.
pub fn tensor_matches_filters(name: &str, includes: &[String], excludes: &[String]) -> bool {
    (includes.is_empty() || includes.iter().any(|p| wildcard_match(name, p)))
        && !excludes.iter().any(|p| wildcard_match(name, p))
}

/// Return one row per tensor in the union of the two checkpoints, sorted by name.
pub fn diff_checkpoints(baseline: &Path, candidate: &Path) -> Result<Vec<TensorDiff>, String> {
    diff_checkpoints_filtered(baseline, candidate, &[], &[])
}

/// Like [`diff_checkpoints`], keeping only tensors whose names pass the
/// include/exclude wildcard filters.
pub fn diff_checkpoints_filtered(
    baseline: &Path,
    candidate: &Path,
    includes: &[String],
    excludes: &[String],
) -> Result<Vec<TensorDiff>, String> {
    let baseline = read_safetensors(baseline).map_err(|e| format!("Baseline: {e}"))?;
    let candidate = read_safetensors(candidate).map_err(|e| format!("Candidate: {e}"))?;
    let mut pairs: BTreeMap<&str, (Option<&TensorData>, Option<&TensorData>)> = BTreeMap::new();
    for tensor in &baseline {
        pairs.entry(&tensor.name).or_default().0 = Some(tensor);
    }
    for tensor in &candidate {
        pairs.entry(&tensor.name).or_default().1 = Some(tensor);
    }
    Ok(pairs
        .into_iter()
        .filter(|(name, _)| tensor_matches_filters(name, includes, excludes))
        .map(|(name, (a, b))| compare_tensor(name, a, b))
        .collect())
}

fn compare_tensor(name: &str, a: Option<&TensorData>, b: Option<&TensorData>) -> TensorDiff {
    let mut row = TensorDiff {
        name: name.to_owned(),
        status: match (a, b) {
            (None, _) => "missing_in_baseline",
            (_, None) => "missing_in_candidate",
            _ => "matched",
        },
        baseline_dtype: a.map(|t| t.dtype.as_str()),
        candidate_dtype: b.map(|t| t.dtype.as_str()),
        dtype_changed: a.zip(b).map(|(a, b)| a.dtype != b.dtype),
        size_delta_bytes: b.map_or(0, |t| t.raw.len() as i64) - a.map_or(0, |t| t.raw.len() as i64),
        cosine_similarity: None,
        max_abs_diff: None,
        reason: None,
    };
    if let (Some(a), Some(b)) = (a, b) {
        match compare_values(a, b) {
            Ok((cosine, max_diff)) => {
                row.cosine_similarity = cosine;
                row.max_abs_diff = Some(max_diff);
                if cosine.is_none() {
                    row.reason = Some("cosine undefined for zero norm");
                }
            }
            Err(reason) => row.reason = Some(reason),
        }
    }
    row
}

fn compare_values(a: &TensorData, b: &TensorData) -> Result<(Option<f64>, f64), &'static str> {
    if a.shape != b.shape {
        return Err("shape mismatch");
    }
    // The decoder uses chunks_exact, which would ignore a trailing partial value.
    for tensor in [a, b] {
        let expected = tensor
            .shape
            .iter()
            .try_fold(tensor.dtype.size_bytes(), |n, &d| n.checked_mul(d));
        if expected != Some(tensor.raw.len()) {
            return Err("data length does not match shape");
        }
    }
    let x = a.to_f32().map_err(|_| "unsupported baseline dtype")?;
    let y = b.to_f32().map_err(|_| "unsupported candidate dtype")?;
    if x.is_empty() {
        return Err("empty tensor");
    }

    let (dot, norm_product) = cosine_terms(&x, &y);
    if !norm_product.is_finite() || !dot.is_finite() {
        return Err("non-finite values");
    }
    let cosine = if norm_product != 0.0 {
        Some(dot / norm_product)
    } else {
        None
    };
    Ok((cosine, max_abs_diff(&x, &y)))
}

#[cfg(test)]
mod tests {
    use super::{tensor_matches_filters, wildcard_match};

    #[test]
    fn wildcard_matching() {
        assert!(wildcard_match("encoder.layer.0.weight", "encoder.*"));
        assert!(wildcard_match("encoder.layer.0.weight", "*.weight"));
        assert!(wildcard_match("encoder.layer.0.weight", "encoder*.weight"));
        assert!(wildcard_match("encoder.layer.0.weight", "*"));
        assert!(wildcard_match("encoder.weight", "encoder.weight"));
        assert!(!wildcard_match("decoder.weight", "encoder.*"));
        assert!(!wildcard_match("encoder.weight", ""));
        assert!(wildcard_match("", "*"));
        assert!(wildcard_match("", ""));
    }

    #[test]
    fn include_exclude_filters() {
        let includes = vec!["encoder.*".to_string()];
        let excludes = vec!["*.bias".to_string()];
        assert!(tensor_matches_filters(
            "encoder.weight",
            &includes,
            &excludes
        ));
        assert!(!tensor_matches_filters(
            "encoder.bias",
            &includes,
            &excludes
        ));
        assert!(!tensor_matches_filters(
            "decoder.weight",
            &includes,
            &excludes
        ));
        assert!(tensor_matches_filters("anything", &[], &[]));
    }
}
