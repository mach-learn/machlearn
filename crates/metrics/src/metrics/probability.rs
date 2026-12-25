// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, ArrayView1, ArrayView2};

use machlearn_core::core::{MlError, Result, validate_sample_weights};

/// Returns binary cross-entropy for positive-class probabilities.
///
/// Exact zero and one probabilities are clipped to `f64::EPSILON` and
/// `1 - f64::EPSILON`, respectively, so the result remains finite. Values
/// outside `[0, 1]` are rejected rather than clipped.
///
/// # Errors
///
/// Returns an error for empty or different-length inputs, non-finite or
/// out-of-range probabilities, a target collection without exactly two
/// observed classes, or a positive label absent from the targets.
pub fn binary_log_loss<Label>(
    actual: ArrayView1<'_, Label>,
    positive_probabilities: ArrayView1<'_, f64>,
    positive_label: &Label,
) -> Result<f64>
where
    Label: Clone + Ord,
{
    binary_log_loss_with_weights(
        actual,
        positive_probabilities,
        positive_label,
        Array1::ones(actual.len()).view(),
    )
}

/// Returns the weighted mean binary cross-entropy for positive-class
/// probabilities.
///
/// Rows with a weight of zero are ignored, as if they were absent, but must
/// still hold valid values.
///
/// # Errors
///
/// Returns the same errors as [`binary_log_loss`], and an error when the weight
/// count differs from the row count, a weight is negative or non-finite,
/// or the weights do not have a positive, finite sum.
pub fn binary_log_loss_with_weights<Label>(
    actual: ArrayView1<'_, Label>,
    positive_probabilities: ArrayView1<'_, f64>,
    positive_label: &Label,
    weights: ArrayView1<'_, f64>,
) -> Result<f64>
where
    Label: Clone + Ord,
{
    validate_binary_inputs(actual, positive_probabilities, weights, positive_label)?;
    let total_weight: f64 = weights.iter().sum();
    let upper = 1.0 - f64::EPSILON;
    let loss = actual
        .iter()
        .zip(positive_probabilities)
        .zip(weights)
        .map(|((label, &probability), &weight)| {
            let probability = probability.clamp(f64::EPSILON, upper);
            if label == positive_label {
                -probability.ln() * weight / total_weight
            } else {
                -(1.0 - probability).ln() * weight / total_weight
            }
        })
        .sum();
    finite_result("binary_log_loss", loss)
}

/// Returns cross-entropy loss for multiclass probabilities.
///
/// `probabilities` holds one row per sample and one column per entry of
/// `classes`, in the same order; a row's contribution is the negative log
/// of the probability its actual label was assigned. Exact zero
/// probabilities are clipped to `f64::EPSILON` so the result remains
/// finite.
///
/// # Errors
///
/// Returns an error for empty input, a row or column count mismatch, a
/// non-finite or out-of-range probability, or an actual label absent from
/// `classes`.
pub fn multiclass_log_loss<Label>(
    actual: ArrayView1<'_, Label>,
    probabilities: ArrayView2<'_, f64>,
    classes: &[Label],
) -> Result<f64>
where
    Label: Ord,
{
    multiclass_log_loss_with_weights(
        actual,
        probabilities,
        classes,
        Array1::ones(actual.len()).view(),
    )
}

/// Returns the weighted mean cross-entropy loss for multiclass probabilities.
///
/// Rows with a weight of zero are ignored, as if they were absent, but must
/// still hold valid values.
///
/// # Errors
///
/// Returns the same errors as [`multiclass_log_loss`], and an error when the weight
/// count differs from the row count, a weight is negative or non-finite,
/// or the weights do not have a positive, finite sum.
pub fn multiclass_log_loss_with_weights<Label>(
    actual: ArrayView1<'_, Label>,
    probabilities: ArrayView2<'_, f64>,
    classes: &[Label],
    weights: ArrayView1<'_, f64>,
) -> Result<f64>
where
    Label: Ord,
{
    if actual.is_empty() {
        return Err(MlError::EmptyMetricInput);
    }
    if actual.len() != probabilities.nrows() {
        return Err(MlError::MismatchedMetricInput {
            actual: actual.len(),
            predicted: probabilities.nrows(),
        });
    }
    if probabilities.ncols() != classes.len() {
        return Err(MlError::MismatchedClassCount {
            expected: classes.len(),
            actual: probabilities.ncols(),
        });
    }
    validate_sample_weights(weights, actual.len())?;

    let total_weight: f64 = weights.iter().sum();
    let upper = 1.0 - f64::EPSILON;
    let mut loss = 0.0;
    for (row, label) in actual.iter().enumerate() {
        let class_index = classes
            .binary_search(label)
            .map_err(|_| MlError::UnknownLabel { index: row })?;
        let probability = probabilities[[row, class_index]];
        if !probability.is_finite() {
            return Err(MlError::NonFiniteProbability { index: row });
        }
        if !(0.0..=1.0).contains(&probability) {
            return Err(MlError::InvalidProbability {
                index: row,
                value: probability,
            });
        }
        loss += -probability.clamp(f64::EPSILON, upper).ln() * weights[row] / total_weight;
    }
    finite_result("multiclass_log_loss", loss)
}

/// Returns the area under the binary receiver-operating-characteristic curve.
///
/// This is the probability that a randomly selected positive observation has a
/// higher score than a randomly selected negative observation. Tied scores
/// receive half credit through average ranks.
///
/// # Errors
///
/// Returns an error for empty or different-length inputs, non-finite or
/// out-of-range probabilities, a target collection without exactly two
/// observed classes, or a positive label absent from the targets.
pub fn roc_auc_score<Label>(
    actual: ArrayView1<'_, Label>,
    positive_probabilities: ArrayView1<'_, f64>,
    positive_label: &Label,
) -> Result<f64>
where
    Label: Clone + Ord,
{
    roc_auc_score_with_weights(
        actual,
        positive_probabilities,
        positive_label,
        Array1::ones(actual.len()).view(),
    )
}

/// Returns the area under the binary receiver-operating-characteristic curve,
/// with every positive and negative pair weighted by the product of its two
/// weights.
///
/// Rows with a weight of zero are ignored, as if they were absent, but must
/// still hold valid values.
///
/// # Errors
///
/// Returns the same errors as [`roc_auc_score`], and an error when the weight
/// count differs from the row count, a weight is negative or non-finite,
/// or the weights do not have a positive, finite sum.
pub fn roc_auc_score_with_weights<Label>(
    actual: ArrayView1<'_, Label>,
    positive_probabilities: ArrayView1<'_, f64>,
    positive_label: &Label,
    weights: ArrayView1<'_, f64>,
) -> Result<f64>
where
    Label: Clone + Ord,
{
    validate_binary_inputs(actual, positive_probabilities, weights, positive_label)?;
    let is_positive: Vec<bool> = actual.iter().map(|label| label == positive_label).collect();
    let auc = weighted_auc(&is_positive, positive_probabilities, weights);
    finite_result("roc_auc_score", auc)
}

/// Returns the macro-averaged one-vs-rest area under the
/// receiver-operating-characteristic curve for multiclass probabilities.
///
/// `probabilities` holds one row per sample and one column per entry of
/// `classes`, in the same order. Every class in turn is scored as the
/// "positive" class against every other class pooled as "negative", using
/// the same rank-based computation as [`roc_auc_score`]; the reported
/// score is the unweighted mean of those per-class scores.
///
/// # Errors
///
/// Returns an error for empty input, a row or column count mismatch, a
/// non-finite or out-of-range probability, or fewer than two classes.
pub fn roc_auc_score_ovr<Label>(
    actual: ArrayView1<'_, Label>,
    probabilities: ArrayView2<'_, f64>,
    classes: &[Label],
) -> Result<f64>
where
    Label: PartialEq,
{
    roc_auc_score_ovr_with_weights(
        actual,
        probabilities,
        classes,
        Array1::ones(actual.len()).view(),
    )
}

/// Returns the macro-averaged one-vs-rest area under the receiver-operating-
/// characteristic curve, with rows weighted as in
/// [`roc_auc_score_with_weights`]. Classes still count equally in the
/// average.
///
/// Rows with a weight of zero are ignored, as if they were absent, but must
/// still hold valid values.
///
/// # Errors
///
/// Returns the same errors as [`roc_auc_score_ovr`], and an error when the weight
/// count differs from the row count, a weight is negative or non-finite,
/// or the weights do not have a positive, finite sum.
pub fn roc_auc_score_ovr_with_weights<Label>(
    actual: ArrayView1<'_, Label>,
    probabilities: ArrayView2<'_, f64>,
    classes: &[Label],
    weights: ArrayView1<'_, f64>,
) -> Result<f64>
where
    Label: PartialEq,
{
    if actual.is_empty() {
        return Err(MlError::EmptyMetricInput);
    }
    if actual.len() != probabilities.nrows() {
        return Err(MlError::MismatchedMetricInput {
            actual: actual.len(),
            predicted: probabilities.nrows(),
        });
    }
    if probabilities.ncols() != classes.len() {
        return Err(MlError::MismatchedClassCount {
            expected: classes.len(),
            actual: probabilities.ncols(),
        });
    }
    validate_sample_weights(weights, actual.len())?;
    if classes.len() < 2 {
        return Err(MlError::InsufficientClasses {
            required: 2,
            actual: classes.len(),
        });
    }
    for ((row, column), &probability) in probabilities.indexed_iter() {
        let flat_index = row * classes.len() + column;
        if !probability.is_finite() {
            return Err(MlError::NonFiniteProbability { index: flat_index });
        }
        if !(0.0..=1.0).contains(&probability) {
            return Err(MlError::InvalidProbability {
                index: flat_index,
                value: probability,
            });
        }
    }

    let mut total = 0.0;
    for (class_index, class) in classes.iter().enumerate() {
        let is_positive: Vec<bool> = actual.iter().map(|label| label == class).collect();
        total += weighted_auc(&is_positive, probabilities.column(class_index), weights);
    }
    #[allow(clippy::cast_precision_loss)]
    let macro_auc = total / classes.len() as f64;
    finite_result("roc_auc_score_ovr", macro_auc)
}

/// The binary AUC of `scores` against `is_positive`, without any input
/// validation; shared by [`roc_auc_score`] and [`roc_auc_score_ovr`].
///
/// Each group of tied scores beats the negative weight ranked below it, and
/// half of the negative weight within it. The result is NaN when either class
/// has no weight.
#[allow(clippy::float_cmp)]
fn weighted_auc(
    is_positive: &[bool],
    scores: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> f64 {
    let mut ranked: Vec<_> = scores
        .iter()
        .copied()
        .zip(is_positive.iter().copied())
        .zip(weights.iter().copied())
        .collect();
    ranked.sort_by(|((left, _), _), ((right, _), _)| left.total_cmp(right));

    let mut positive_total = 0.0;
    let mut negative_total = 0.0;
    let mut beaten = 0.0;
    for group in ranked.chunk_by(|((left, _), _), ((right, _), _)| left == right) {
        let mut positive = 0.0;
        let mut negative = 0.0;
        for &((_, is_positive), weight) in group {
            if is_positive {
                positive += weight;
            } else {
                negative += weight;
            }
        }
        beaten += positive * (negative_total + negative / 2.0);
        positive_total += positive;
        negative_total += negative;
    }

    let auc = beaten / (positive_total * negative_total);
    // Rounding can push a perfect ranking just above one.
    if auc > 1.0 { 1.0 } else { auc }
}

fn validate_binary_inputs<Label>(
    actual: ArrayView1<'_, Label>,
    probabilities: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    positive_label: &Label,
) -> Result<()>
where
    Label: Clone + Ord,
{
    if actual.is_empty() {
        return Err(MlError::EmptyMetricInput);
    }
    if actual.len() != probabilities.len() {
        return Err(MlError::MismatchedMetricInput {
            actual: actual.len(),
            predicted: probabilities.len(),
        });
    }
    for (index, &probability) in probabilities.iter().enumerate() {
        if !probability.is_finite() {
            return Err(MlError::NonFiniteProbability { index });
        }
        if !(0.0..=1.0).contains(&probability) {
            return Err(MlError::InvalidProbability {
                index,
                value: probability,
            });
        }
    }

    validate_sample_weights(weights, actual.len())?;

    let mut classes: Vec<_> = actual
        .iter()
        .zip(weights)
        .filter(|(_label, weight)| **weight > 0.0)
        .map(|(label, _weight)| label)
        .collect();
    classes.sort_unstable();
    classes.dedup();
    if classes.len() != 2 {
        return Err(MlError::ExpectedBinaryTargets {
            class_count: classes.len(),
        });
    }
    if classes.binary_search(&positive_label).is_err() {
        return Err(MlError::PositiveLabelNotFound);
    }
    Ok(())
}

fn finite_result(metric: &'static str, result: f64) -> Result<f64> {
    if !result.is_finite() {
        return Err(MlError::NonFiniteMetricResult { metric });
    }
    Ok(result)
}
