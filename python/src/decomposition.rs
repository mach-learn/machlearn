use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::error::{require_fitted, to_py_err};

/// Principal component analysis.
#[pyclass(name = "PCA")]
pub struct PyPca {
    config: machlearn::PrincipalComponentAnalysis,
    fitted: Option<machlearn::FittedPrincipalComponentAnalysis>,
}

#[pymethods]
impl PyPca {
    #[new]
    #[pyo3(signature = (n_components=None))]
    fn new(n_components: Option<usize>) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::PrincipalComponentAnalysis::new()
                .with_n_components(n_components)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits principal components to `records`.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Projects `records` onto the fitted principal components.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before transform()"))?;
        let transformed = fitted.transform(records.as_array()).map_err(to_py_err)?;
        Ok(transformed.into_pyarray(py))
    }

    /// Fits to `records`, then immediately projects them.
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self.config.fit(records.as_array()).map_err(to_py_err)?;
        let transformed = fitted.transform(records.as_array()).map_err(to_py_err)?;
        self.fitted = Some(fitted);
        Ok(transformed.into_pyarray(py))
    }

    /// Returns the fraction of total training-data variance captured by
    /// each retained component.
    #[getter]
    fn explained_variance_ratio<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("call fit() before reading explained_variance_ratio")
        })?;
        Ok(fitted.explained_variance_ratio().clone().into_pyarray(py))
    }

    /// Returns one unit-length principal axis per row, in decreasing order of
    /// explained variance.
    #[getter]
    fn components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading components")?;
        Ok(fitted.components().clone().into_pyarray(py))
    }

    /// Returns the per-feature mean subtracted before projecting.
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading mean")?;
        Ok(fitted.mean().clone().into_pyarray(py))
    }

    /// Returns the training-data variance captured by each component.
    #[getter]
    fn explained_variance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading explained_variance")?;
        Ok(fitted.explained_variance().clone().into_pyarray(py))
    }

    /// Maps projected rows back to the original features. The result is exact
    /// only when every component was kept.
    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = require_fitted(&self.fitted, "inverse_transform()")?;
        let restored = fitted
            .inverse_transform(records.as_array())
            .map_err(to_py_err)?;
        Ok(restored.into_pyarray(py))
    }
}
