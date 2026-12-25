// `ArrayView1` is a lightweight view descriptor; accepting it by value avoids
// requiring callers to borrow a temporary view.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, ArrayView1};

use machlearn_core::core::{MlError, Result, validate_sample_weights};

/// Returns the mean squared difference between actual and predicted values.
///
/// # Errors
///
/// Returns an error for empty, different-length, or non-finite inputs, or when
/// the computation produces a non-finite result.
pub fn mean_squared_error(
    actual: ArrayView1<'_, f64>,
    predicted: ArrayView1<'_, f64>,
) -> Result<f64> {
    mean_squared_error_with_weights(actual, predicted, Array1::ones(actual.len()).view())
}

/// Returns the weighted mean squared difference between actual and predicted
/// values.
///
/// Rows with a weight of zero do not affect the result, but must still hold
/// valid values.
///
/// # Errors
///
/// Returns the same errors as [`mean_squared_error`], and an error when the weight
/// count differs from the row count, a weight is negative or non-finite,
/// or the weights do not have a positive, finite sum.
pub fn mean_squared_error_with_weights(
    actual: ArrayView1<'_, f64>,
    predicted: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_inputs(actual, predicted)?;
    validate_sample_weights(weights, actual.len())?;
    let total_weight: f64 = weights.iter().sum();
    let result = actual
        .iter()
        .zip(predicted)
        .zip(weights)
        .map(|((&actual, &predicted), &weight)| {
            let difference = actual - predicted;
            weight * (difference * difference) / total_weight
        })
        .sum();
    finite_result("mean_squared_error", result)
}

/// Returns the square root of the mean squared error.
///
/// # Errors
///
/// Returns an error for empty, different-length, or non-finite inputs, or when
/// the computation produces a non-finite result.
pub fn root_mean_squared_error(
    actual: ArrayView1<'_, f64>,
    predicted: ArrayView1<'_, f64>,
) -> Result<f64> {
    root_mean_squared_error_with_weights(actual, predicted, Array1::ones(actual.len()).view())
}

/// Returns the square root of the weighted mean squared error.
///
/// Rows with a weight of zero do not affect the result, but must still hold
/// valid values.
///
/// # Errors
///
/// Returns the same errors as [`root_mean_squared_error`], and an error when the weight
/// count differs from the row count, a weight is negative or non-finite,
/// or the weights do not have a positive, finite sum.
pub fn root_mean_squared_error_with_weights(
    actual: ArrayView1<'_, f64>,
    predicted: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<f64> {
    let result = mean_squared_error_with_weights(actual, predicted, weights)?.sqrt();
    finite_result("root_mean_squared_error", result)
}

/// Returns the mean absolute difference between actual and predicted values.
///
/// # Errors
///
/// Returns an error for empty, different-length, or non-finite inputs, or when
/// the computation produces a non-finite result.
pub fn mean_absolute_error(
    actual: ArrayView1<'_, f64>,
    predicted: ArrayView1<'_, f64>,
) -> Result<f64> {
    mean_absolute_error_with_weights(actual, predicted, Array1::ones(actual.len()).view())
}

/// Returns the weighted mean absolute difference between actual and predicted
/// values.
///
/// Rows with a weight of zero do not affect the result, but must still hold
/// valid values.
///
/// # Errors
///
/// Returns the same errors as [`mean_absolute_error`], and an error when the weight
/// count differs from the row count, a weight is negative or non-finite,
/// or the weights do not have a positive, finite sum.
pub fn mean_absolute_error_with_weights(
    actual: ArrayView1<'_, f64>,
    predicted: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_inputs(actual, predicted)?;
    validate_sample_weights(weights, actual.len())?;
    let total_weight: f64 = weights.iter().sum();
    let result = actual
        .iter()
        .zip(predicted)
        .zip(weights)
        .map(|((&actual, &predicted), &weight)| weight * (actual - predicted).abs() / total_weight)
        .sum();
    finite_result("mean_absolute_error", result)
}

/// Returns the coefficient of determination, commonly called R-squared.
///
/// A value of one represents perfect predictions. Values may be negative when
/// predictions perform worse than always predicting the actual-target mean.
///
/// # Errors
///
/// Returns an error for empty, different-length, or non-finite inputs. It also
/// returns [`MlError::ConstantTargets`] when R-squared is undefined because all
/// actual targets are identical, and an error for non-finite intermediate or
/// final results.
pub fn r2_score(actual: ArrayView1<'_, f64>, predicted: ArrayView1<'_, f64>) -> Result<f64> {
    r2_score_with_weights(actual, predicted, Array1::ones(actual.len()).view())
}

/// Returns the coefficient of determination, with every squared deviation and
/// the actual-target mean weighted.
///
/// Rows with a weight of zero do not affect the result, but must still hold
/// valid values.
///
/// # Errors
///
/// Returns the same errors as [`r2_score`], and an error when the weight
/// count differs from the row count, a weight is negative or non-finite,
/// or the weights do not have a positive, finite sum.
pub fn r2_score_with_weights(
    actual: ArrayView1<'_, f64>,
    predicted: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_inputs(actual, predicted)?;
    validate_sample_weights(weights, actual.len())?;
    let total_weight: f64 = weights.iter().sum();
    let actual_mean = finite_result(
        "r2_score",
        actual
            .iter()
            .zip(weights)
            .map(|(value, weight)| weight * value / total_weight)
            .sum(),
    )?;

    let residual_sum: f64 = actual
        .iter()
        .zip(predicted)
        .zip(weights)
        .map(|((&actual, &predicted), &weight)| {
            let difference = actual - predicted;
            weight * (difference * difference)
        })
        .sum();
    let total_sum: f64 = actual
        .iter()
        .zip(weights)
        .map(|(&actual, &weight)| {
            let difference = actual - actual_mean;
            weight * (difference * difference)
        })
        .sum();
    finite_result("r2_score", residual_sum)?;
    finite_result("r2_score", total_sum)?;

    if total_sum == 0.0 {
        return Err(MlError::ConstantTargets);
    }
    finite_result("r2_score", 1.0 - residual_sum / total_sum)
}

fn validate_inputs(actual: ArrayView1<'_, f64>, predicted: ArrayView1<'_, f64>) -> Result<()> {
    if actual.is_empty() {
        return Err(MlError::EmptyMetricInput);
    }
    if actual.len() != predicted.len() {
        return Err(MlError::MismatchedMetricInput {
            actual: actual.len(),
            predicted: predicted.len(),
        });
    }
    if let Some(index) = actual.iter().position(|value| !value.is_finite()) {
        return Err(MlError::NonFiniteActualTarget { index });
    }
    if let Some(index) = predicted.iter().position(|value| !value.is_finite()) {
        return Err(MlError::NonFinitePrediction { index });
    }
    Ok(())
}

fn finite_result(metric: &'static str, result: f64) -> Result<f64> {
    if !result.is_finite() {
        return Err(MlError::NonFiniteMetricResult { metric });
    }
    Ok(result)
}
