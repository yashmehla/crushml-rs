//! Compare the tensors of two checkpoints, GGUF files, or ONNX models by name, independent of file order.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;

use crate::engine::is_onnx_path;
use crate::gguf_reader::{read_gguf, GgufTensor, GgufType};
use crate::onnx::{read_model_file, read_tensors, ModelTensor, ModelTensorData};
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

impl TensorDiff {
    /// True when the tensor matched exactly without a dtype or size change.
    pub fn is_identical(&self) -> bool {
        self.status == "matched"
            && self.exact_match == Some(true)
            && self.dtype_changed == Some(false)
            && self.size_delta_bytes == 0
    }
}

/// Aggregate counts and finite metric extrema over the complete checkpoint diff.
#[derive(Debug, Default, Serialize)]
pub struct DiffSummary {
    pub total: usize,
    pub matched: usize,
    pub identical: usize,
    pub changed: usize,
    pub missing_in_baseline: usize,
    pub missing_in_candidate: usize,
    pub dtype_changed: usize,
    pub worst_cosine: Option<f64>,
    pub max_abs_diff: Option<f64>,
}

impl DiffSummary {
    pub fn from_rows(rows: &[TensorDiff]) -> Self {
        let mut summary = Self {
            total: rows.len(),
            ..Self::default()
        };
        for row in rows {
            if row.baseline_dtype.is_none() {
                summary.missing_in_baseline += 1;
            } else if row.candidate_dtype.is_none() {
                summary.missing_in_candidate += 1;
            } else {
                summary.matched += 1;
                if row.is_identical() {
                    summary.identical += 1;
                } else {
                    summary.changed += 1;
                }
                summary.dtype_changed += usize::from(row.dtype_changed == Some(true));
            }
            if let Some(v) = row.cosine_similarity.filter(|v| v.is_finite()) {
                summary.worst_cosine = Some(summary.worst_cosine.map_or(v, |old| old.min(v)));
            }
            if let Some(v) = row.max_abs_diff.filter(|v| v.is_finite()) {
                summary.max_abs_diff = Some(summary.max_abs_diff.map_or(v, |old| old.max(v)));
            }
        }
        summary
    }
}

fn is_gguf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

/// Return one row per tensor in the union of the two checkpoints, sorted by name.
///
/// Both inputs have to be `.safetensors` checkpoints, both `.gguf` files, or both `.onnx` models.
pub fn diff_checkpoints(baseline: &Path, candidate: &Path) -> Result<Vec<TensorDiff>, String> {
    match (is_onnx_path(baseline), is_onnx_path(candidate)) {
        (true, true) => return diff_onnx(baseline, candidate),
        (false, false) => {}
        _ => {
            return Err(format!(
                "Cannot compare {} with {}: an .onnx model can only be compared with another .onnx model",
                baseline.display(),
                candidate.display()
            ))
        }
    }
    match (is_gguf_path(baseline), is_gguf_path(candidate)) {
        (true, true) => return diff_gguf(baseline, candidate),
        (false, false) => {}
        _ => {
            return Err(format!(
                "Cannot diff mixed checkpoint formats: '{}' and '{}' (both inputs must be .gguf or both must be .safetensors)",
                baseline.display(),
                candidate.display()
            ))
        }
    }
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
        .map(|(name, (a, b))| compare_tensor(name, a, b))
        .collect())
}

fn diff_gguf(baseline: &Path, candidate: &Path) -> Result<Vec<TensorDiff>, String> {
    let baseline = read_gguf(baseline).map_err(|e| format!("Baseline: {e}"))?;
    let candidate = read_gguf(candidate).map_err(|e| format!("Candidate: {e}"))?;
    let mut pairs: BTreeMap<&str, (Option<&GgufTensor>, Option<&GgufTensor>)> = BTreeMap::new();
    for tensor in &baseline.tensors {
        pairs.entry(&tensor.name).or_default().0 = Some(tensor);
    }
    for tensor in &candidate.tensors {
        pairs.entry(&tensor.name).or_default().1 = Some(tensor);
    }
    Ok(pairs
        .into_iter()
        .map(|(name, (a, b))| compare_gguf_tensor(name, a, b))
        .collect())
}

fn compare_gguf_tensor(name: &str, a: Option<&GgufTensor>, b: Option<&GgufTensor>) -> TensorDiff {
    let side = |t: &GgufTensor| (t.dtype.as_str(), t.raw.len());
    let values = a.zip(b).map(|(a, b)| compare_gguf_values(a, b));
    diff_row(name, a.map(side), b.map(side), values)
}

fn check_gguf_raw_len(tensor: &GgufTensor) -> Result<(), &'static str> {
    let (block_len, block_bytes) = tensor.dtype.block();
    let row = tensor.shape.last().copied().unwrap_or(1);
    if row % block_len != 0 {
        return Err("data length does not match shape");
    }
    let expected = tensor
        .shape
        .iter()
        .try_fold(1_usize, |n, &d| n.checked_mul(d))
        .and_then(|n| (n / block_len).checked_mul(block_bytes));
    if expected != Some(tensor.raw.len()) {
        return Err("data length does not match shape");
    }
    Ok(())
}

fn compare_gguf_values(a: &GgufTensor, b: &GgufTensor) -> Result<Comparison, &'static str> {
    if a.shape != b.shape {
        return Err("shape mismatch");
    }
    check_gguf_raw_len(a)?;
    check_gguf_raw_len(b)?;
    if let (GgufType::Plain(da), GgufType::Plain(db)) = (&a.dtype, &b.dtype) {
        if da == db && is_exact_non_float(da) {
            if a.raw.is_empty() {
                return Err("empty tensor");
            }
            return Ok(compare_non_float_raw(da, &a.raw, &b.raw));
        }
    }
    let x = a.to_f32().map_err(|_| "unsupported baseline dtype")?;
    let y = b.to_f32().map_err(|_| "unsupported candidate dtype")?;
    compare_float_slices(&x, &y, a.dtype == b.dtype && a.raw == b.raw)
}

fn diff_onnx(baseline: &Path, candidate: &Path) -> Result<Vec<TensorDiff>, String> {
    let read = |path: &Path| read_model_file(path).and_then(|model| read_tensors(&model));
    let baseline = read(baseline).map_err(|e| format!("Baseline: {e}"))?;
    let candidate = read(candidate).map_err(|e| format!("Candidate: {e}"))?;
    let mut pairs: BTreeMap<&str, (Option<&ModelTensor>, Option<&ModelTensor>)> = BTreeMap::new();
    for tensor in &baseline {
        pairs.entry(&tensor.name).or_default().0 = Some(tensor);
    }
    for tensor in &candidate {
        pairs.entry(&tensor.name).or_default().1 = Some(tensor);
    }
    Ok(pairs
        .into_iter()
        .map(|(name, (a, b))| {
            let side = |t: &ModelTensor| (t.stored_type, t.stored_bytes);
            let values = a.zip(b).map(|(a, b)| compare_onnx_values(a, b));
            diff_row(name, a.map(side), b.map(side), values)
        })
        .collect())
}

fn compare_onnx_values(a: &ModelTensor, b: &ModelTensor) -> Result<Comparison, &'static str> {
    if a.dims != b.dims {
        return Err("shape mismatch");
    }
    let same_type = a.stored_type == b.stored_type;
    match (&a.data, &b.data) {
        (ModelTensorData::Values(x), ModelTensorData::Values(y)) => {
            let mut comparison = compare_values(x, y)?;
            // Equal decoded values can still be stored differently.
            if let Comparison::Float { exact_match, .. } = &mut comparison {
                *exact_match &= same_type;
            }
            Ok(comparison)
        }
        (ModelTensorData::Opaque(x), ModelTensorData::Opaque(y)) if same_type => {
            Ok(Comparison::NonFloat {
                max_diff: None,
                exact_match: x == y,
            })
        }
        (ModelTensorData::Opaque(_), _) => Err("unsupported baseline dtype"),
        _ => Err("unsupported candidate dtype"),
    }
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
    let side = |t: &TensorData| (t.dtype.as_str(), t.raw.len());
    let values = a.zip(b).map(|(a, b)| compare_values(a, b));
    diff_row(name, a.map(side), b.map(side), values)
}

/// Build a row from the dtype and size of each side and, if both exist, their values.
fn diff_row(
    name: &str,
    a: Option<(&'static str, usize)>,
    b: Option<(&'static str, usize)>,
    values: Option<Result<Comparison, &'static str>>,
) -> TensorDiff {
    let mut row = TensorDiff {
        name: name.to_owned(),
        status: match (a, b) {
            (None, _) => "missing_in_baseline",
            (_, None) => "missing_in_candidate",
            _ => "matched",
        },
        baseline_dtype: a.map(|(dtype, _)| dtype),
        candidate_dtype: b.map(|(dtype, _)| dtype),
        dtype_changed: a.zip(b).map(|(a, b)| a.0 != b.0),
        size_delta_bytes: b.map_or(0, |(_, size)| size as i64)
            - a.map_or(0, |(_, size)| size as i64),
        cosine_similarity: None,
        max_abs_diff: None,
        sqnr_db: None,
        rmse: None,
        exact_match: None,
        reason: None,
    };
    if let Some(values) = values {
        match values {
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

fn compare_non_float_raw(dtype: &DType, a_raw: &[u8], b_raw: &[u8]) -> Comparison {
    if *dtype == DType::BOOL {
        let identical = a_raw.iter().zip(b_raw).all(|(&x, &y)| (x != 0) == (y != 0));
        return Comparison::NonFloat {
            max_diff: None,
            exact_match: identical,
        };
    }
    let (exact_match, max_diff) = match dtype {
        DType::I16 => int_max_abs_diff::<2, _>(a_raw, b_raw, |x, y| {
            u64::from(i16::from_le_bytes(x).abs_diff(i16::from_le_bytes(y)))
        }),
        DType::U16 => int_max_abs_diff::<2, _>(a_raw, b_raw, |x, y| {
            u64::from(u16::from_le_bytes(x).abs_diff(u16::from_le_bytes(y)))
        }),
        DType::I32 => int_max_abs_diff::<4, _>(a_raw, b_raw, |x, y| {
            u64::from(i32::from_le_bytes(x).abs_diff(i32::from_le_bytes(y)))
        }),
        DType::U32 => int_max_abs_diff::<4, _>(a_raw, b_raw, |x, y| {
            u64::from(u32::from_le_bytes(x).abs_diff(u32::from_le_bytes(y)))
        }),
        DType::I64 => int_max_abs_diff::<8, _>(a_raw, b_raw, |x, y| {
            i64::from_le_bytes(x).abs_diff(i64::from_le_bytes(y))
        }),
        DType::U64 => int_max_abs_diff::<8, _>(a_raw, b_raw, |x, y| {
            u64::from_le_bytes(x).abs_diff(u64::from_le_bytes(y))
        }),
        _ => unreachable!("non-float dtype was pre-checked"),
    };
    Comparison::NonFloat {
        max_diff: Some(max_diff),
        exact_match,
    }
}

fn compare_float_slices(
    x: &[f32],
    y: &[f32],
    exact_match: bool,
) -> Result<Comparison, &'static str> {
    if x.is_empty() {
        return Err("empty tensor");
    }
    let (dot, norm_product) = cosine_terms(x, y);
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
        max_diff: max_abs_diff(x, y),
        sqnr: sqnr_db(x, y),
        rmse: rmse(x, y),
        exact_match,
    })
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
        return Ok(compare_non_float_raw(&a.dtype, &a.raw, &b.raw));
    }
    let x = a.to_f32().map_err(|_| "unsupported baseline dtype")?;
    let y = b.to_f32().map_err(|_| "unsupported candidate dtype")?;
    compare_float_slices(&x, &y, a.dtype == b.dtype && a.raw == b.raw)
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
    fn compare_gguf_tensor_rejects_mismatched_lengths_and_shapes() {
        let short_q4 = GgufTensor {
            name: "w".into(),
            dtype: GgufType::Q4_0,
            shape: vec![32],
            offset: 0,
            raw: vec![0; 17],
        };
        let row = compare_gguf_tensor("w", Some(&short_q4), Some(&short_q4));
        assert!(row.cosine_similarity.is_none());
        assert_eq!(row.reason, Some("data length does not match shape"));

        let unaligned_q4 = GgufTensor {
            name: "w".into(),
            dtype: GgufType::Q4_0,
            shape: vec![16],
            offset: 0,
            raw: vec![0; 9],
        };
        let row = compare_gguf_tensor("w", Some(&unaligned_q4), Some(&unaligned_q4));
        assert_eq!(row.reason, Some("data length does not match shape"));

        let a = GgufTensor {
            name: "w".into(),
            dtype: GgufType::Q4_0,
            shape: vec![32],
            offset: 0,
            raw: vec![0; 18],
        };
        let b = GgufTensor {
            name: "w".into(),
            dtype: GgufType::Q8_0,
            shape: vec![64],
            offset: 0,
            raw: vec![0; 68],
        };
        let row = compare_gguf_tensor("w", Some(&a), Some(&b));
        assert_eq!(row.status, "matched");
        assert_eq!(row.baseline_dtype, Some("Q4_0"));
        assert_eq!(row.candidate_dtype, Some("Q8_0"));
        assert_eq!(row.dtype_changed, Some(true));
        assert_eq!(row.reason, Some("shape mismatch"));
    }
}
