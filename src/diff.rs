//! Compare checkpoint tensors by name, independent of file order.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;

use crate::quantize::{cosine_terms, max_abs_diff, rmse, sqnr_db};
use crate::safetensors::{read_safetensors, DType, TensorData};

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
    pub sqnr_db: Option<f64>,
    pub rmse: Option<f64>,
    pub exact_match: Option<bool>,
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

enum Comparison {
    Float {
        cosine: Option<f64>,
        max_diff: f64,
        sqnr: Option<f64>,
        rmse: Option<f64>,
        exact_match: bool,
    },
    NonFloat {
        max_diff: Option<f64>,
        exact_match: bool,
    },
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
        sqnr_db: None,
        rmse: None,
        exact_match: None,
        reason: None,
    };
    if let (Some(a), Some(b)) = (a, b) {
        match compare_values(a, b) {
            Ok(Comparison::Float {
                cosine,
                max_diff,
                sqnr,
                rmse,
                exact_match,
            }) => {
                row.cosine_similarity = cosine;
                row.max_abs_diff = Some(max_diff);
                row.sqnr_db = sqnr;
                row.rmse = rmse;
                row.exact_match = Some(exact_match);
                if cosine.is_none() {
                    row.reason = Some("cosine undefined for zero norm");
                }
            }
            Ok(Comparison::NonFloat {
                max_diff,
                exact_match,
            }) => {
                row.max_abs_diff = max_diff;
                row.exact_match = Some(exact_match);
                row.reason = Some(if exact_match {
                    "exact match (non-float)"
                } else {
                    "values differ (non-float)"
                });
            }
            Err(reason) => row.reason = Some(reason),
        }
    }
    row
}

fn is_exact_non_float(dtype: &DType) -> bool {
    matches!(
        dtype,
        DType::I64 | DType::I32 | DType::I16 | DType::U64 | DType::U32 | DType::U16 | DType::BOOL
    )
}

fn int_max_abs_diff<const N: usize, F>(a: &[u8], b: &[u8], abs_diff: F) -> (bool, f64)
where
    F: Fn([u8; N], [u8; N]) -> u64,
{
    let mut identical = true;
    let mut max_diff = 0_u64;
    for (ca, cb) in a.chunks_exact(N).zip(b.chunks_exact(N)) {
        let ba: [u8; N] = ca.try_into().expect("chunk matches element width");
        let bb: [u8; N] = cb.try_into().expect("chunk matches element width");
        if ba != bb {
            identical = false;
            max_diff = max_diff.max(abs_diff(ba, bb));
        }
    }
    (identical, max_diff as f64)
}

fn compare_non_float(a: &TensorData, b: &TensorData) -> Comparison {
    if a.dtype == DType::BOOL {
        let identical = a
            .raw
            .iter()
            .zip(&b.raw)
            .all(|(&x, &y)| (x != 0) == (y != 0));
        return Comparison::NonFloat {
            max_diff: None,
            exact_match: identical,
        };
    }
    let (exact_match, max_diff) = match a.dtype {
        DType::I16 => int_max_abs_diff::<2, _>(&a.raw, &b.raw, |x, y| {
            u64::from(i16::from_le_bytes(x).abs_diff(i16::from_le_bytes(y)))
        }),
        DType::U16 => int_max_abs_diff::<2, _>(&a.raw, &b.raw, |x, y| {
            u64::from(u16::from_le_bytes(x).abs_diff(u16::from_le_bytes(y)))
        }),
        DType::I32 => int_max_abs_diff::<4, _>(&a.raw, &b.raw, |x, y| {
            u64::from(i32::from_le_bytes(x).abs_diff(i32::from_le_bytes(y)))
        }),
        DType::U32 => int_max_abs_diff::<4, _>(&a.raw, &b.raw, |x, y| {
            u64::from(u32::from_le_bytes(x).abs_diff(u32::from_le_bytes(y)))
        }),
        DType::I64 => int_max_abs_diff::<8, _>(&a.raw, &b.raw, |x, y| {
            i64::from_le_bytes(x).abs_diff(i64::from_le_bytes(y))
        }),
        DType::U64 => int_max_abs_diff::<8, _>(&a.raw, &b.raw, |x, y| {
            u64::from_le_bytes(x).abs_diff(u64::from_le_bytes(y))
        }),
        _ => unreachable!("non-float dtype was pre-checked"),
    };
    Comparison::NonFloat {
        max_diff: Some(max_diff),
        exact_match,
    }
}

fn compare_values(a: &TensorData, b: &TensorData) -> Result<Comparison, &'static str> {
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
    if a.dtype == b.dtype && is_exact_non_float(&a.dtype) {
        if a.raw.is_empty() {
            return Err("empty tensor");
        }
        return Ok(compare_non_float(a, b));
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
    Ok(Comparison::Float {
        cosine,
        max_diff: max_abs_diff(&x, &y),
        sqnr: sqnr_db(&x, &y),
        rmse: rmse(&x, &y),
        exact_match: a.dtype == b.dtype && a.raw == b.raw,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_tensor_rejects_mismatched_raw_lengths() {
        let mut partial = TensorData::from_f32("partial", vec![1], &[1.0]);
        partial.raw.push(0);
        let short = TensorData::from_f32("short", vec![2], &[1.0]);

        for tensor in [partial, short] {
            let row = compare_tensor(&tensor.name, Some(&tensor), Some(&tensor));
            assert!(row.cosine_similarity.is_none());
            assert!(row.max_abs_diff.is_none());
            assert_eq!(row.reason, Some("data length does not match shape"));
        }
    }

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
