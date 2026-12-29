use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::dataset::PyDataset;
use crate::error::{require_fitted, to_py_err};
use crate::options::parse_class_weight;

/// The `gamma` argument, as Python passes it.
#[derive(FromPyObject)]
pub enum Gamma {
    #[pyo3(annotation = "float")]
    Value(f64),
    #[pyo3(annotation = "str")]
    Rule(String),
}

fn parse_kernel(
    kernel: &str,
    gamma: Gamma,
    degree: u32,
    coef0: f64,
) -> PyResult<machlearn::Kernel> {
    let gamma = match gamma {
        Gamma::Value(value) => machlearn::Gamma::Value(value),
        Gamma::Rule(rule) => match rule.as_str() {
            "scale" => machlearn::Gamma::Scale,
            "auto" => machlearn::Gamma::Auto,
            other => {
                return Err(PyValueError::new_err(format!(
                    "gamma must be \"scale\", \"auto\", or a positive number; received {other:?}"
                )));
            }
        },
    };
    match kernel {
        "linear" => Ok(machlearn::Kernel::Linear),
        "rbf" => Ok(machlearn::Kernel::Rbf { gamma }),
        "poly" => Ok(machlearn::Kernel::Polynomial {
            gamma,
            degree,
            coef0,
        }),
        "sigmoid" => Ok(machlearn::Kernel::Sigmoid { gamma, coef0 }),
        other => Err(PyValueError::new_err(format!(
            "kernel must be \"linear\", \"rbf\", \"poly\", or \"sigmoid\"; received {other:?}"
        ))),
    }
}

/// Support vector classification with a linear, RBF, polynomial, or sigmoid
/// kernel.
///
/// More than two classes are handled one-vs-one. Scale the features first.
/// `fit` takes `records` and integer `targets` rather than a `Dataset`.
#[pyclass(name = "SupportVectorClassifier")]
pub struct PySupportVectorClassifier {
    config: machlearn::SupportVectorClassifier,
    fitted: Option<machlearn::FittedSupportVectorClassifier<i64>>,
}

#[pymethods]
impl PySupportVectorClassifier {
    #[new]
    #[pyo3(signature = (c=1.0, kernel="rbf", gamma=Gamma::Rule("scale".to_owned()), class_weight=None, *, degree=3, coef0=0.0, tolerance=1e-3, max_iterations=10_000_000))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        c: f64,
        kernel: &str,
        gamma: Gamma,
        class_weight: Option<&str>,
        degree: u32,
        coef0: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::SupportVectorClassifier::new()
                .with_c(c)
                .map_err(to_py_err)?
                .with_kernel(parse_kernel(kernel, gamma, degree, coef0)?)
                .with_class_weight(parse_class_weight(class_weight)?)
                .with_tolerance(tolerance)
                .map_err(to_py_err)?
                .with_max_iterations(max_iterations)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the model to `records` and integer `targets` (two or more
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

    /// Predicts the class of each row of `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = require_fitted(&self.fitted, "predict()")?;
        let predictions = fitted.predict(records.as_array()).map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Scores each row against every pair of classes, in the order (0, 1),
    /// (0, 2), ..., (1, 2). A positive score favors the second class of the
    /// pair. With two classes the result is one-dimensional.
    fn decision_function<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let fitted = require_fitted(&self.fitted, "decision_function()")?;
        let scores = fitted
            .decision_function(records.as_array())
            .map_err(to_py_err)?;
        Ok(if scores.ncols() == 1 {
            scores.column(0).to_owned().into_pyarray(py).into_any()
        } else {
            scores.into_pyarray(py).into_any()
        })
    }

    /// Returns the observed classes in sorted order.
    #[getter]
    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = require_fitted(&self.fitted, "reading classes")?;
        Ok(fitted.classes().to_vec().into_pyarray(py))
    }

    /// Returns the positions of the support vectors in the training data.
    #[getter]
    fn support_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let fitted = require_fitted(&self.fitted, "reading support_indices")?;
        Ok(fitted.support_indices().to_vec().into_pyarray(py))
    }

    /// Returns the support vectors, one per row.
    #[getter]
    fn support_vectors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading support_vectors")?;
        Ok(fitted.support_vectors().clone().into_pyarray(py))
    }
}

/// Epsilon-support vector regression with a linear, RBF, polynomial, or
/// sigmoid kernel. Scale the features first.
#[pyclass(name = "SupportVectorRegressor")]
pub struct PySupportVectorRegressor {
    config: machlearn::SupportVectorRegressor,
    fitted: Option<machlearn::FittedSupportVectorRegressor>,
}

#[pymethods]
impl PySupportVectorRegressor {
    #[new]
    #[pyo3(signature = (c=1.0, kernel="rbf", gamma=Gamma::Rule("scale".to_owned()), epsilon=0.1, *, degree=3, coef0=0.0, tolerance=1e-3, max_iterations=10_000_000))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        c: f64,
        kernel: &str,
        gamma: Gamma,
        epsilon: f64,
        degree: u32,
        coef0: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::SupportVectorRegressor::new()
                .with_c(c)
                .map_err(to_py_err)?
                .with_epsilon(epsilon)
                .map_err(to_py_err)?
                .with_kernel(parse_kernel(kernel, gamma, degree, coef0)?)
                .with_tolerance(tolerance)
                .map_err(to_py_err)?
                .with_max_iterations(max_iterations)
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

    /// Predicts a value for each row of `records`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = require_fitted(&self.fitted, "predict()")?;
        let predictions = fitted.predict(records.as_array()).map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Returns the positions of the support vectors in the training data.
    #[getter]
    fn support_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let fitted = require_fitted(&self.fitted, "reading support_indices")?;
        Ok(fitted.support_indices().to_vec().into_pyarray(py))
    }

    /// Returns the support vectors, one per row.
    #[getter]
    fn support_vectors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading support_vectors")?;
        Ok(fitted.support_vectors().clone().into_pyarray(py))
    }
}
