use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::dataset::PyDataset;
use crate::error::to_py_err;
use crate::options::parse_class_weight;

/// Ordinary least-squares linear regression.
#[pyclass(name = "LinearRegression")]
pub struct PyLinearRegression {
    config: machlearn::LinearRegression,
    fitted: Option<machlearn::FittedLinearRegression>,
}

#[pymethods]
impl PyLinearRegression {
    #[new]
    #[pyo3(signature = (fit_intercept=true))]
    fn new(fit_intercept: bool) -> Self {
        Self {
            config: machlearn::LinearRegression::new().with_intercept(fit_intercept),
            fitted: None,
        }
    }

    /// Fits the model to `dataset`.
    #[pyo3(signature = (dataset, sample_weight=None))]
    fn fit(
        &mut self,
        dataset: &PyDataset,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let fitted = match sample_weight {
            Some(weights) => self.config.fit_weighted(&dataset.inner, weights.as_array()),
            None => self.config.fit(&dataset.inner),
        };
        self.fitted = Some(fitted.map_err(to_py_err)?);
        Ok(())
    }

    /// Predicts continuous targets for `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict()"))?;
        let predictions = fitted.predict(records.as_array()).map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Returns the fitted coefficients, one per input feature.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading coefficients"))?;
        Ok(fitted.coefficients().clone().into_pyarray(py))
    }

    /// Returns the fitted intercept.
    #[getter]
    fn intercept(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading intercept"))?;
        Ok(fitted.intercept())
    }
}

/// Binary logistic regression.
///
/// Takes raw `records`/`targets` arrays rather than a `Dataset`, because
/// `machlearn::LogisticRegression::fit` requires a label type implementing
/// `Ord` (to determine a deterministic negative/positive class order),
/// which `f64` (the label type `Dataset` is bound to in this crate) does
/// not implement — `NaN` breaks a total order. Integer class labels (`0`/`1`,
/// or any two distinct integers) sidestep that without introducing a second
/// public `Dataset` type in this starter phase.
#[pyclass(name = "LogisticRegression")]
pub struct PyLogisticRegression {
    config: machlearn::LogisticRegression,
    fitted: Option<machlearn::FittedLogisticRegression<i64>>,
}

#[pymethods]
impl PyLogisticRegression {
    #[new]
    #[pyo3(signature = (fit_intercept=true, class_weight=None, *, alpha=1.0, max_iterations=100, tolerance=1e-10))]
    fn new(
        fit_intercept: bool,
        class_weight: Option<&str>,
        alpha: f64,
        max_iterations: usize,
        tolerance: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::LogisticRegression::new()
                .with_intercept(fit_intercept)
                .with_class_weight(parse_class_weight(class_weight)?)
                .with_regularization(alpha)
                .map_err(to_py_err)?
                .with_max_iterations(max_iterations)
                .map_err(to_py_err)?
                .with_tolerance(tolerance)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the model to `records` and integer `targets` (exactly two
    /// distinct values).
    #[pyo3(signature = (records, targets, sample_weight=None))]
    fn fit(
        &mut self,
        records: PyReadonlyArray2<'_, f64>,
        targets: PyReadonlyArray1<'_, i64>,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let dataset =
            machlearn::Dataset::new(records.as_array().to_owned(), targets.as_array().to_owned())
                .map_err(to_py_err)?;
        let fitted = match sample_weight {
            Some(weights) => self.config.fit_weighted(&dataset, weights.as_array()),
            None => self.config.fit(&dataset),
        };
        self.fitted = Some(fitted.map_err(to_py_err)?);
        Ok(())
    }

    /// Predicts class labels for `records` using a 0.5 probability threshold.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict()"))?;
        let predictions = fitted.predict(records.as_array()).map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Predicts one probability column per class, in `[negative, positive]`
    /// order (see `classes`).
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict_proba()"))?;
        let probabilities = fitted
            .predict_probabilities(records.as_array())
            .map_err(to_py_err)?;
        Ok(probabilities.into_pyarray(py))
    }

    /// Returns the two observed classes in `[negative, positive]` order.
    #[getter]
    fn classes(&self) -> PyResult<(i64, i64)> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading classes"))?;
        let classes = fitted.classes();
        Ok((classes[0], classes[1]))
    }

    /// Returns the fitted coefficients, one per input feature.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading coefficients"))?;
        Ok(fitted.coefficients().clone().into_pyarray(py))
    }

    /// Returns the fitted intercept.
    #[getter]
    fn intercept(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading intercept"))?;
        Ok(fitted.intercept())
    }
}

/// Ridge (L2-regularized) linear regression.
#[pyclass(name = "RidgeRegression")]
pub struct PyRidgeRegression {
    config: machlearn::RidgeRegression,
    fitted: Option<machlearn::FittedRidgeRegression>,
}

#[pymethods]
impl PyRidgeRegression {
    #[new]
    #[pyo3(signature = (alpha, fit_intercept=true))]
    fn new(alpha: f64, fit_intercept: bool) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::RidgeRegression::new(alpha)
                .map_err(to_py_err)?
                .with_intercept(fit_intercept),
            fitted: None,
        })
    }

    /// Fits the model to `dataset`.
    #[pyo3(signature = (dataset, sample_weight=None))]
    fn fit(
        &mut self,
        dataset: &PyDataset,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let fitted = match sample_weight {
            Some(weights) => self.config.fit_weighted(&dataset.inner, weights.as_array()),
            None => self.config.fit(&dataset.inner),
        };
        self.fitted = Some(fitted.map_err(to_py_err)?);
        Ok(())
    }

    /// Predicts continuous targets for `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict()"))?;
        let predictions = fitted.predict(records.as_array()).map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Returns the fitted coefficients, one per input feature.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading coefficients"))?;
        Ok(fitted.coefficients().clone().into_pyarray(py))
    }

    /// Returns the fitted intercept.
    #[getter]
    fn intercept(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading intercept"))?;
        Ok(fitted.intercept())
    }
}

/// Lasso (L1-regularized) linear regression.
#[pyclass(name = "LassoRegression")]
pub struct PyLassoRegression {
    config: machlearn::LassoRegression,
    fitted: Option<machlearn::FittedLassoRegression>,
}

#[pymethods]
impl PyLassoRegression {
    #[new]
    #[pyo3(signature = (alpha, fit_intercept=true, *, max_iterations=1000, tolerance=1e-4))]
    fn new(
        alpha: f64,
        fit_intercept: bool,
        max_iterations: usize,
        tolerance: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::LassoRegression::new(alpha)
                .map_err(to_py_err)?
                .with_intercept(fit_intercept)
                .with_max_iterations(max_iterations)
                .map_err(to_py_err)?
                .with_tolerance(tolerance)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the model to `dataset`.
    #[pyo3(signature = (dataset, sample_weight=None))]
    fn fit(
        &mut self,
        dataset: &PyDataset,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let fitted = match sample_weight {
            Some(weights) => self.config.fit_weighted(&dataset.inner, weights.as_array()),
            None => self.config.fit(&dataset.inner),
        };
        self.fitted = Some(fitted.map_err(to_py_err)?);
        Ok(())
    }

    /// Predicts continuous targets for `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict()"))?;
        let predictions = fitted.predict(records.as_array()).map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Returns the fitted coefficients, one per input feature.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading coefficients"))?;
        Ok(fitted.coefficients().clone().into_pyarray(py))
    }

    /// Returns the fitted intercept.
    #[getter]
    fn intercept(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading intercept"))?;
        Ok(fitted.intercept())
    }
}

/// Elastic Net (combined L1/L2-regularized) linear regression.
#[pyclass(name = "ElasticNetRegression")]
pub struct PyElasticNetRegression {
    config: machlearn::ElasticNetRegression,
    fitted: Option<machlearn::FittedElasticNetRegression>,
}

#[pymethods]
impl PyElasticNetRegression {
    #[new]
    #[pyo3(signature = (alpha, l1_ratio, fit_intercept=true, *, max_iterations=1000, tolerance=1e-4))]
    fn new(
        alpha: f64,
        l1_ratio: f64,
        fit_intercept: bool,
        max_iterations: usize,
        tolerance: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::ElasticNetRegression::new(alpha, l1_ratio)
                .map_err(to_py_err)?
                .with_intercept(fit_intercept)
                .with_max_iterations(max_iterations)
                .map_err(to_py_err)?
                .with_tolerance(tolerance)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the model to `dataset`.
    #[pyo3(signature = (dataset, sample_weight=None))]
    fn fit(
        &mut self,
        dataset: &PyDataset,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let fitted = match sample_weight {
            Some(weights) => self.config.fit_weighted(&dataset.inner, weights.as_array()),
            None => self.config.fit(&dataset.inner),
        };
        self.fitted = Some(fitted.map_err(to_py_err)?);
        Ok(())
    }

    /// Predicts continuous targets for `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict()"))?;
        let predictions = fitted.predict(records.as_array()).map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Returns the fitted coefficients, one per input feature.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading coefficients"))?;
        Ok(fitted.coefficients().clone().into_pyarray(py))
    }

    /// Returns the fitted intercept.
    #[getter]
    fn intercept(&self) -> PyResult<f64> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading intercept"))?;
        Ok(fitted.intercept())
    }
}

/// Linear discriminant analysis (multi-class).
///
/// Takes raw `records`/integer `targets` arrays rather than a `Dataset`,
/// for the same reason as `LogisticRegression`: `fit` requires a label type
/// implementing `Ord`, which `f64` does not.
#[pyclass(name = "LinearDiscriminantAnalysis")]
pub struct PyLinearDiscriminantAnalysis {
    fitted: Option<machlearn::FittedLinearDiscriminantAnalysis<i64>>,
}

#[pymethods]
impl PyLinearDiscriminantAnalysis {
    #[new]
    fn new() -> Self {
        Self { fitted: None }
    }

    /// Fits the model to `records` and integer `targets`.
    fn fit(
        &mut self,
        records: PyReadonlyArray2<'_, f64>,
        targets: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<()> {
        let dataset =
            machlearn::Dataset::new(records.as_array().to_owned(), targets.as_array().to_owned())
                .map_err(to_py_err)?;
        self.fitted = Some(
            machlearn::LinearDiscriminantAnalysis::new()
                .fit(&dataset)
                .map_err(to_py_err)?,
        );
        Ok(())
    }

    /// Predicts class labels for `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict()"))?;
        let predictions = fitted.predict(records.as_array()).map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Predicts one probability column per class, in `classes` order.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before predict_proba()"))?;
        let probabilities = fitted
            .predict_probabilities(records.as_array())
            .map_err(to_py_err)?;
        Ok(probabilities.into_pyarray(py))
    }

    /// Returns the observed classes in sorted order (matching the column
    /// order of `predict_proba`).
    #[getter]
    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading classes"))?;
        let classes = ndarray::Array1::from_vec(fitted.classes().to_vec());
        Ok(classes.into_pyarray(py))
    }
}

/// One-vs-rest logistic regression for three or more classes.
///
/// Takes raw `records`/integer `targets` arrays rather than a `Dataset`,
/// for the same reason as `LogisticRegression`.
#[pyclass(name = "MulticlassLogisticRegression")]
pub struct PyMulticlassLogisticRegression {
    config: machlearn::MulticlassLogisticRegression,
    fitted: Option<machlearn::FittedMulticlassLogisticRegression<i64>>,
}

impl PyMulticlassLogisticRegression {
    fn fitted(
        &self,
        action: &str,
    ) -> PyResult<&machlearn::FittedMulticlassLogisticRegression<i64>> {
        self.fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err(format!("call fit() before {action}")))
    }
}

#[pymethods]
impl PyMulticlassLogisticRegression {
    #[new]
    #[pyo3(signature = (alpha=1.0, fit_intercept=true, class_weight=None, *, max_iterations=100, tolerance=1e-10))]
    fn new(
        alpha: f64,
        fit_intercept: bool,
        class_weight: Option<&str>,
        max_iterations: usize,
        tolerance: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::MulticlassLogisticRegression::new()
                .with_regularization(alpha)
                .map_err(to_py_err)?
                .with_intercept(fit_intercept)
                .with_class_weight(parse_class_weight(class_weight)?)
                .with_max_iterations(max_iterations)
                .map_err(to_py_err)?
                .with_tolerance(tolerance)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the model to `records` and integer `targets` (three or more
    /// distinct values).
    #[pyo3(signature = (records, targets, sample_weight=None))]
    fn fit(
        &mut self,
        records: PyReadonlyArray2<'_, f64>,
        targets: PyReadonlyArray1<'_, i64>,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let dataset =
            machlearn::Dataset::new(records.as_array().to_owned(), targets.as_array().to_owned())
                .map_err(to_py_err)?;
        let fitted = match sample_weight {
            Some(weights) => self.config.fit_weighted(&dataset, weights.as_array()),
            None => self.config.fit(&dataset),
        };
        self.fitted = Some(fitted.map_err(to_py_err)?);
        Ok(())
    }

    /// Predicts the most probable class for each row of `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let predictions = self
            .fitted("predict()")?
            .predict(records.as_array())
            .map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Predicts one probability column per class, in `classes` order.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let probabilities = self
            .fitted("predict_proba()")?
            .predict_probabilities(records.as_array())
            .map_err(to_py_err)?;
        Ok(probabilities.into_pyarray(py))
    }

    /// Returns the observed classes in sorted order (matching the column
    /// order of `predict_proba`).
    #[getter]
    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let classes = self.fitted("reading classes")?.classes().to_vec();
        Ok(classes.into_pyarray(py))
    }

    /// Returns the fitted coefficients, one row per class and one column per
    /// input feature.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self.fitted("reading coefficients")?;
        Ok(fitted.coefficients().clone().into_pyarray(py))
    }

    /// Returns the fitted intercepts, one per class.
    #[getter]
    fn intercepts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted("reading intercepts")?;
        Ok(fitted.intercepts().clone().into_pyarray(py))
    }
}
