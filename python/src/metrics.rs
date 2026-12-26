use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::error::to_py_err;
use crate::options::{ZeroDivision, parse_averaging, parse_zero_division};

fn metric_options(
    average: &str,
    zero_division: &ZeroDivision,
) -> PyResult<machlearn::ClassificationMetricOptions> {
    Ok(machlearn::ClassificationMetricOptions::new()
        .with_averaging(parse_averaging(average)?)
        .with_zero_division(parse_zero_division(zero_division)?))
}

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
/// positive, averaged across all classes, including for two classes.
///
/// `average` is `"macro"`, `"weighted"`, or `"micro"`. `zero_division` is the
/// value of a class with nothing to divide by (`0` or `1`), or `"error"`.
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None, *, average="macro", zero_division=ZeroDivision::Value(0)))]
pub fn precision_score(
    actual: PyReadonlyArray1<'_, i64>,
    predicted: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    average: &str,
    zero_division: ZeroDivision,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    let options = metric_options(average, &zero_division)?;
    match sample_weight {
        Some(weights) => {
            machlearn::precision_score_with_weights(actual, predicted, weights.as_array(), options)
        }
        None => machlearn::precision_score_with_options(actual, predicted, options),
    }
    .map_err(to_py_err)
}

/// Recall: of the rows actually positive, the fraction predicted positive
/// averaged across all classes. The options are as for `precision_score`.
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None, *, average="macro", zero_division=ZeroDivision::Value(0)))]
pub fn recall_score(
    actual: PyReadonlyArray1<'_, i64>,
    predicted: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    average: &str,
    zero_division: ZeroDivision,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    let options = metric_options(average, &zero_division)?;
    match sample_weight {
        Some(weights) => {
            machlearn::recall_score_with_weights(actual, predicted, weights.as_array(), options)
        }
        None => machlearn::recall_score_with_options(actual, predicted, options),
    }
    .map_err(to_py_err)
}

/// The harmonic mean of precision and recall, averaged across all classes.
/// The options are as for `precision_score`.
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None, *, average="macro", zero_division=ZeroDivision::Value(0)))]
pub fn f1_score(
    actual: PyReadonlyArray1<'_, i64>,
    predicted: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    average: &str,
    zero_division: ZeroDivision,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    let options = metric_options(average, &zero_division)?;
    match sample_weight {
        Some(weights) => {
            machlearn::f1_score_with_weights(actual, predicted, weights.as_array(), options)
        }
        None => machlearn::f1_score_with_options(actual, predicted, options),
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

/// Square root of the mean squared error, in the units of the targets.
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None))]
pub fn root_mean_squared_error(
    actual: PyReadonlyArray1<'_, f64>,
    predicted: PyReadonlyArray1<'_, f64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    match sample_weight {
        Some(weights) => {
            machlearn::root_mean_squared_error_with_weights(actual, predicted, weights.as_array())
        }
        None => machlearn::root_mean_squared_error(actual, predicted),
    }
    .map_err(to_py_err)
}

/// Mean absolute error between actual and predicted continuous targets.
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None))]
pub fn mean_absolute_error(
    actual: PyReadonlyArray1<'_, f64>,
    predicted: PyReadonlyArray1<'_, f64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    match sample_weight {
        Some(weights) => {
            machlearn::mean_absolute_error_with_weights(actual, predicted, weights.as_array())
        }
        None => machlearn::mean_absolute_error(actual, predicted),
    }
    .map_err(to_py_err)
}

/// Log loss of positive-class probabilities for binary classification.
#[pyfunction]
#[pyo3(signature = (actual, positive_probabilities, positive_label, sample_weight=None))]
pub fn binary_log_loss(
    actual: PyReadonlyArray1<'_, i64>,
    positive_probabilities: PyReadonlyArray1<'_, f64>,
    positive_label: i64,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, scores) = (actual.as_array(), positive_probabilities.as_array());
    match sample_weight {
        Some(weights) => machlearn::binary_log_loss_with_weights(
            actual,
            scores,
            &positive_label,
            weights.as_array(),
        ),
        None => machlearn::binary_log_loss(actual, scores, &positive_label),
    }
    .map_err(to_py_err)
}

/// Log loss of a probability matrix whose columns follow `classes`.
#[pyfunction]
#[pyo3(signature = (actual, probabilities, classes, sample_weight=None))]
pub fn multiclass_log_loss(
    actual: PyReadonlyArray1<'_, i64>,
    probabilities: PyReadonlyArray2<'_, f64>,
    classes: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, probabilities) = (actual.as_array(), probabilities.as_array());
    let classes = classes.as_array().to_vec();
    match sample_weight {
        Some(weights) => machlearn::multiclass_log_loss_with_weights(
            actual,
            probabilities,
            &classes,
            weights.as_array(),
        ),
        None => machlearn::multiclass_log_loss(actual, probabilities, &classes),
    }
    .map_err(to_py_err)
}

/// Area under the ROC curve for a probability matrix whose columns follow
/// `classes`: each class is scored against the rest, then averaged equally.
#[pyfunction]
#[pyo3(signature = (actual, probabilities, classes, sample_weight=None))]
pub fn roc_auc_score_ovr(
    actual: PyReadonlyArray1<'_, i64>,
    probabilities: PyReadonlyArray2<'_, f64>,
    classes: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let (actual, probabilities) = (actual.as_array(), probabilities.as_array());
    let classes = classes.as_array().to_vec();
    match sample_weight {
        Some(weights) => machlearn::roc_auc_score_ovr_with_weights(
            actual,
            probabilities,
            &classes,
            weights.as_array(),
        ),
        None => machlearn::roc_auc_score_ovr(actual, probabilities, &classes),
    }
    .map_err(to_py_err)
}

/// Per-class precision, recall, F1 and support, plus overall accuracy.
///
/// Every array has one entry per class, in `classes` order.
#[pyclass(name = "ClassificationReport", frozen)]
pub struct PyClassificationReport {
    /// The classes, in sorted order.
    #[pyo3(get)]
    classes: Py<PyArray1<i64>>,
    /// The precision of each class.
    #[pyo3(get)]
    precision: Py<PyArray1<f64>>,
    /// The recall of each class.
    #[pyo3(get)]
    recall: Py<PyArray1<f64>>,
    /// The F1 score of each class.
    #[pyo3(get)]
    f1: Py<PyArray1<f64>>,
    /// The number of rows in each class, or their total weight.
    #[pyo3(get)]
    support: Py<PyAny>,
    /// The fraction of rows predicted correctly, by weight if weighted.
    #[pyo3(get)]
    accuracy: f64,
}

impl PyClassificationReport {
    fn new<Support: Copy>(
        py: Python<'_>,
        report: &machlearn::ClassificationReport<i64, Support>,
        support_to_py: impl Fn(Vec<Support>) -> Py<PyAny>,
    ) -> Self {
        let entries = report.entries();
        let column = |value: fn(&machlearn::ClassMetrics<i64, Support>) -> f64| {
            let values: Vec<f64> = entries.iter().map(value).collect();
            values.into_pyarray(py).unbind()
        };
        let classes: Vec<i64> = entries.iter().map(|entry| *entry.label()).collect();
        Self {
            classes: classes.into_pyarray(py).unbind(),
            precision: column(|entry| entry.precision()),
            recall: column(|entry| entry.recall()),
            f1: column(|entry| entry.f1()),
            support: support_to_py(entries.iter().map(|entry| entry.support()).collect()),
            accuracy: report.accuracy(),
        }
    }
}

/// Builds a per-class report. `zero_division` is the value of a metric with
/// nothing to divide by (`0` or `1`), or `"error"`.
///
/// `support` holds integer row counts, or total weights when `sample_weight`
/// is given.
#[pyfunction]
#[pyo3(signature = (actual, predicted, sample_weight=None, *, zero_division=ZeroDivision::Value(0)))]
pub fn classification_report(
    py: Python<'_>,
    actual: PyReadonlyArray1<'_, i64>,
    predicted: PyReadonlyArray1<'_, i64>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    zero_division: ZeroDivision,
) -> PyResult<PyClassificationReport> {
    let (actual, predicted) = (actual.as_array(), predicted.as_array());
    let zero_division = parse_zero_division(&zero_division)?;
    if let Some(weights) = sample_weight {
        let report = machlearn::classification_report_with_weights(
            actual,
            predicted,
            weights.as_array(),
            zero_division,
        )
        .map_err(to_py_err)?;
        Ok(PyClassificationReport::new(py, &report, |support| {
            support.into_pyarray(py).into_any().unbind()
        }))
    } else {
        let report =
            machlearn::classification_report_with_zero_division(actual, predicted, zero_division)
                .map_err(to_py_err)?;
        Ok(PyClassificationReport::new(py, &report, |support| {
            let support: Vec<i64> = support.into_iter().map(|count| count as i64).collect();
            support.into_pyarray(py).into_any().unbind()
        }))
    }
}
