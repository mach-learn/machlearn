// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, Array2, ArrayView2};

use machlearn_core::core::{MlError, Result};

/// Rejects any negative feature value.
///
/// Count-based Naive Bayes variants (multinomial, Bernoulli) model features
/// as non-negative frequencies or indicators; a negative value has no
/// meaningful likelihood under either model.
pub(super) fn validate_non_negative_features(records: ArrayView2<'_, f64>) -> Result<()> {
    if let Some(((row, column), _)) = records.indexed_iter().find(|&(_, &value)| value < 0.0) {
        return Err(MlError::NegativeFeature { row, column });
    }
    Ok(())
}

/// Rejects a negative, NaN, or infinite additive-smoothing factor.
pub(super) fn validate_alpha(alpha: f64) -> Result<()> {
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(MlError::InvalidAlpha(alpha));
    }
    Ok(())
}

/// Multiplies every row by its weight.
pub(super) fn weight_rows(mut records: Array2<f64>, weights: &Array1<f64>) -> Array2<f64> {
    for (mut row, &weight) in records.rows_mut().into_iter().zip(weights) {
        row *= weight;
    }
    records
}
