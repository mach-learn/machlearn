use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

use crate::error::to_py_err;

/// Fraction of predicted labels that exactly match the actual labels.
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None))]
pub fn accuracy_score(
    actual: PyReadonlyArray1<'_, i64>,
    predicted: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    match sample_weight {
        Some(weights) => {
            machlearn::accuracy_score_with_weights(actual, predicted, weights.as_array())
        }
        None => machlearn::accuracy_score(actual, predicted),
    }
    .map_err(to_py_err)
}

/// Mean squared error between actual and predicted continuous targets.
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None))]
pub fn mean_squared_error(
    actual: PyReadonlyArray1<'_, f64>,
    predicted: PyReadonlyArray1<'_, f64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    match sample_weight {
        Some(weights) => {
            machlearn::mean_squared_error_with_weights(actual, predicted, weights.as_array())
        }
        None => machlearn::mean_squared_error(actual, predicted),
    }
    .map_err(to_py_err)
}

/// Coefficient of determination (R-squared).
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None))]
pub fn r2_score(
    actual: PyReadonlyArray1<'_, f64>,
    predicted: PyReadonlyArray1<'_, f64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    match sample_weight {
        Some(weights) => machlearn::r2_score_with_weights(actual, predicted, weights.as_array()),
        None => machlearn::r2_score(actual, predicted),
    }
    .map_err(to_py_err)
}

/// Precision: of the rows predicted positive, the fraction actually
/// positive (macro-averaged across classes for more than two classes).
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None))]
pub fn precision_score(
    actual: PyReadonlyArray1<'_, i64>,
    predicted: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    match sample_weight {
        Some(weights) => machlearn::precision_score_with_weights(
            actual,
            predicted,
            weights.as_array(),
            machlearn::ClassificationMetricOptions::new(),
        ),
        None => machlearn::precision_score(actual, predicted),
    }
    .map_err(to_py_err)
}

/// Recall: of the rows actually positive, the fraction predicted positive
/// (macro-averaged across classes for more than two classes).
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None))]
pub fn recall_score(
    actual: PyReadonlyArray1<'_, i64>,
    predicted: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    match sample_weight {
        Some(weights) => machlearn::recall_score_with_weights(
            actual,
            predicted,
            weights.as_array(),
            machlearn::ClassificationMetricOptions::new(),
        ),
        None => machlearn::recall_score(actual, predicted),
    }
    .map_err(to_py_err)
}

/// The harmonic mean of precision and recall (macro-averaged across
/// classes for more than two classes).
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None))]
pub fn f1_score(
    actual: PyReadonlyArray1<'_, i64>,
    predicted: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    match sample_weight {
        Some(weights) => machlearn::f1_score_with_weights(
            actual,
            predicted,
            weights.as_array(),
            machlearn::ClassificationMetricOptions::new(),
        ),
        None => machlearn::f1_score(actual, predicted),
    }
    .map_err(to_py_err)
}

/// Area under the ROC curve for binary classification.
#[pyfunction]
#[pyo3(signature = (actual, positive_probabilities, positive_label, sample_weight=None))]
pub fn roc_auc_score(
    actual: PyReadonlyArray1<'_, i64>,
    positive_probabilities: PyReadonlyArray1<'_, f64>,
    positive_label: i64,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, scores) = (actual.as_array(), positive_probabilities.as_array());
    match sample_weight {
        Some(weights) => machlearn::roc_auc_score_with_weights(
            actual,
            scores,
            &positive_label,
            weights.as_array(),
        ),
        None => machlearn::roc_auc_score(actual, scores, &positive_label),
    }
    .map_err(to_py_err)
}

/// A confusion-matrix grid, of integer counts or float weights, paired with
/// the class labels for its rows and columns.
type ConfusionMatrixResult<'py> = (Bound<'py, PyAny>, Bound<'py, PyArray1<i64>>);

/// Returns `(counts, classes)`: `counts[i, j]` is how many rows with actual
/// class `classes[i]` were predicted as class `classes[j]`, or their total
/// weight when `sample_weight` is given.
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None))]
pub fn confusion_matrix<'py>(
    py: Python<'py>,
    actual: PyReadonlyArray1<'_, i64>,
    predicted: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<ConfusionMatrixResult<'py>> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    let (counts, classes) = if let Some(weights) = sample_weight {
        let matrix =
            machlearn::confusion_matrix_with_weights(actual, predicted, weights.as_array())
                .map_err(to_py_err)?;
        let counts = matrix.counts().to_owned().into_pyarray(py).into_any();
        (counts, matrix.classes().to_vec())
    } else {
        let matrix = machlearn::confusion_matrix(actual, predicted).map_err(to_py_err)?;
        let counts = matrix.counts().mapv(|count| count as i64);
        (
            counts.into_pyarray(py).into_any(),
            matrix.classes().to_vec(),
        )
    };
    let classes = ndarray::Array1::from_vec(classes);
    Ok((counts, classes.into_pyarray(py)))
}
