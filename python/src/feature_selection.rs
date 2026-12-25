use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::error::to_py_err;

fn indices_to_py<'py>(py: Python<'py>, indices: &[usize]) -> Bound<'py, PyArray1<i64>> {
    let indices: Vec<i64> = indices.iter().map(|&index| index as i64).collect();
    indices.into_pyarray(py)
}

/// Removes features whose variance does not exceed a threshold.
#[pyclass(name = "VarianceThreshold")]
pub struct PyVarianceThreshold {
    config: machlearn::VarianceThreshold,
    fitted: Option<machlearn::FittedVarianceThreshold>,
}

impl PyVarianceThreshold {
    fn fitted(&self, action: &str) -> PyResult<&machlearn::FittedVarianceThreshold> {
        self.fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err(format!("call fit() before {action}")))
    }
}

#[pymethods]
impl PyVarianceThreshold {
    #[new]
    #[pyo3(signature = (threshold=0.0))]
    fn new(threshold: f64) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::VarianceThreshold::new()
                .with_threshold(threshold)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Learns which features of `records` vary enough to keep.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Returns only the selected features of `records`.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let transformed = self
            .fitted("transform()")?
            .transform(records.as_array())
            .map_err(to_py_err)?;
        Ok(transformed.into_pyarray(py))
    }

    /// Fits to `records`, then immediately transforms them.
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.fit(records.clone())?;
        self.transform(py, records)
    }

    /// Returns the variance of every input feature.
    #[getter]
    fn variances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted("reading variances")?;
        Ok(fitted.variances().clone().into_pyarray(py))
    }

    /// Returns the column indices of the selected features, in order.
    #[getter]
    fn selected_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = self.fitted("reading selected_indices")?;
        Ok(indices_to_py(py, fitted.selected_indices()))
    }
}

#[derive(Clone, Copy)]
enum ScoreFunction {
    Classification,
    Regression,
}

/// Keeps the `k` features with the highest univariate scores.
///
/// `score_func` is `"f_classif"` for integer class targets or
/// `"f_regression"` for continuous targets.
#[pyclass(name = "SelectKBest")]
pub struct PySelectKBest {
    config: machlearn::SelectKBest,
    score_function: ScoreFunction,
    fitted: Option<machlearn::FittedSelectKBest>,
}

impl PySelectKBest {
    fn fitted(&self, action: &str) -> PyResult<&machlearn::FittedSelectKBest> {
        self.fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err(format!("call fit() before {action}")))
    }
}

#[pymethods]
impl PySelectKBest {
    #[new]
    #[pyo3(signature = (k, score_func="f_classif"))]
    fn new(k: usize, score_func: &str) -> PyResult<Self> {
        let score_function = match score_func {
            "f_classif" => ScoreFunction::Classification,
            "f_regression" => ScoreFunction::Regression,
            other => {
                return Err(PyValueError::new_err(format!(
                    "score_func must be \"f_classif\" or \"f_regression\"; received {other:?}"
                )));
            }
        };
        Ok(Self {
            config: machlearn::SelectKBest::new(k),
            score_function,
            fitted: None,
        })
    }

    /// Scores every feature of `records` against `targets`: an integer array
    /// for `"f_classif"`, or a float array for `"f_regression"`.
    fn fit(
        &mut self,
        records: PyReadonlyArray2<'_, f64>,
        targets: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let records = records.as_array();
        let fitted = match self.score_function {
            ScoreFunction::Classification => {
                let targets: PyReadonlyArray1<'_, i64> = targets.extract()?;
                self.config
                    .fit(records, targets.as_array(), machlearn::f_classif)
            }
            ScoreFunction::Regression => {
                let targets: PyReadonlyArray1<'_, f64> = targets.extract()?;
                self.config
                    .fit(records, targets.as_array(), machlearn::f_regression)
            }
        };
        self.fitted = Some(fitted.map_err(to_py_err)?);
        Ok(())
    }

    /// Returns only the selected features of `records`.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let transformed = self
            .fitted("transform()")?
            .transform(records.as_array())
            .map_err(to_py_err)?;
        Ok(transformed.into_pyarray(py))
    }

    /// Fits to `records` and `targets`, then immediately transforms `records`.
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
        targets: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.fit(records.clone(), targets)?;
        self.transform(py, records)
    }

    /// Returns the score of every input feature.
    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted("reading scores")?;
        Ok(fitted.scores().clone().into_pyarray(py))
    }

    /// Returns the column indices of the selected features, in order.
    #[getter]
    fn selected_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = self.fitted("reading selected_indices")?;
        Ok(indices_to_py(py, fitted.selected_indices()))
    }
}

/// ANOVA F-statistic of every feature against integer class `targets`.
#[pyfunction]
pub fn f_classif<'py>(
    py: Python<'py>,
    records: PyReadonlyArray2<'_, f64>,
    targets: PyReadonlyArray1<'_, i64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let scores = machlearn::f_classif(records.as_array(), targets.as_array()).map_err(to_py_err)?;
    Ok(scores.into_pyarray(py))
}

/// F-statistic of every feature's linear relationship with continuous
/// `targets`.
#[pyfunction]
pub fn f_regression<'py>(
    py: Python<'py>,
    records: PyReadonlyArray2<'_, f64>,
    targets: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let scores =
        machlearn::f_regression(records.as_array(), targets.as_array()).map_err(to_py_err)?;
    Ok(scores.into_pyarray(py))
}
