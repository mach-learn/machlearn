use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::error::{require_fitted, to_py_err};

/// Feature-wise standardization (zero mean, unit variance).
#[pyclass(name = "StandardScaler")]
pub struct PyStandardScaler {
    config: machlearn::StandardScaler,
    fitted: Option<machlearn::FittedStandardScaler>,
}

#[pymethods]
impl PyStandardScaler {
    #[new]
    #[pyo3(signature = (with_mean=true, with_std=true))]
    fn new(with_mean: bool, with_std: bool) -> Self {
        Self {
            config: machlearn::StandardScaler::default()
                .with_mean(with_mean)
                .with_std(with_std),
            fitted: None,
        }
    }

    /// Learns the per-feature offset and scale from `records`.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Applies the learned offset and scale to `records`.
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

    /// Fits to `records`, then immediately transforms them.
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

    /// Returns the offset subtracted from each feature.
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading mean")?;
        Ok(fitted.mean().clone().into_pyarray(py))
    }

    /// Returns the divisor applied to each feature.
    #[getter]
    fn scale<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = require_fitted(&self.fitted, "reading scale")?;
        Ok(fitted.scale().clone().into_pyarray(py))
    }
}

/// Replaces missing (`NaN`) feature values with a learned per-column
/// statistic.
#[pyclass(name = "SimpleImputer")]
pub struct PySimpleImputer {
    config: machlearn::SimpleImputer,
    fitted: Option<machlearn::FittedSimpleImputer>,
}

#[pymethods]
impl PySimpleImputer {
    /// Creates an imputer using the mean of each column's observed values.
    #[staticmethod]
    fn mean() -> Self {
        Self {
            config: machlearn::SimpleImputer::mean(),
            fitted: None,
        }
    }

    /// Creates an imputer using the median of each column's observed values.
    #[staticmethod]
    fn median() -> Self {
        Self {
            config: machlearn::SimpleImputer::median(),
            fitted: None,
        }
    }

    /// Creates an imputer that fills every missing value with `value`.
    #[staticmethod]
    fn constant(value: f64) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::SimpleImputer::constant(value).map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Learns the per-column fill values from `records`.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Replaces missing values in `records` with the learned fill values.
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

    /// Fits to `records`, then immediately transforms them.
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

    /// Returns the learned per-column fill values.
    #[getter]
    fn fill_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading fill_values"))?;
        Ok(fitted.fill_values().clone().into_pyarray(py))
    }
}

/// Polynomial and interaction feature expansion.
#[pyclass(name = "PolynomialFeatures")]
pub struct PyPolynomialFeatures {
    config: machlearn::PolynomialFeatures,
    fitted: Option<machlearn::FittedPolynomialFeatures>,
}

#[pymethods]
impl PyPolynomialFeatures {
    #[new]
    #[pyo3(signature = (degree, include_bias=true, interaction_only=false))]
    fn new(degree: usize, include_bias: bool, interaction_only: bool) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::PolynomialFeatures::new(degree)
                .map_err(to_py_err)?
                .with_include_bias(include_bias)
                .with_interaction_only(interaction_only),
            fitted: None,
        })
    }

    /// Learns the output feature layout from `records`.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Expands `records` into polynomial/interaction features.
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

    /// Fits to `records`, then immediately expands them.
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
}

/// Encodes string labels as sorted integer codes.
///
/// `labels` is a list of strings.
#[pyclass(name = "LabelEncoder")]
pub struct PyLabelEncoder {
    fitted: Option<machlearn::FittedLabelEncoder<String>>,
}

#[pymethods]
impl PyLabelEncoder {
    #[new]
    fn new() -> Self {
        Self { fitted: None }
    }

    /// Learns the sorted set of unique `labels`.
    fn fit(&mut self, labels: Vec<String>) -> PyResult<()> {
        let labels = ndarray::Array1::from_vec(labels);
        self.fitted = Some(
            machlearn::LabelEncoder::new()
                .fit(labels.view())
                .map_err(to_py_err)?,
        );
        Ok(())
    }

    /// Encodes `labels` as integer codes.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        labels: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before transform()"))?;
        let labels = ndarray::Array1::from_vec(labels);
        let encoded = fitted.transform(labels.view()).map_err(to_py_err)?;
        let encoded: ndarray::Array1<i64> = encoded.mapv(|value| value as i64);
        Ok(encoded.into_pyarray(py))
    }

    /// Decodes integer `codes` back into their original string labels.
    fn inverse_transform(&self, codes: Vec<i64>) -> PyResult<Vec<String>> {
        let fitted = self.fitted.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("call fit() before reading inverse_transform")
        })?;
        let codes: Vec<usize> = codes.iter().map(|&code| code as usize).collect();
        let codes = ndarray::Array1::from_vec(codes);
        let decoded = fitted.inverse_transform(codes.view()).map_err(to_py_err)?;
        Ok(decoded.to_vec())
    }

    /// Returns the observed classes in sorted order.
    #[getter]
    fn classes(&self) -> PyResult<Vec<String>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading classes"))?;
        Ok(fitted.classes().to_vec())
    }
}

/// Encodes string labels as one-hot indicator columns.
///
/// `labels` is a list of strings.
#[pyclass(name = "OneHotEncoder")]
pub struct PyOneHotEncoder {
    config: machlearn::OneHotEncoder,
    fitted: Option<machlearn::FittedOneHotEncoder<String>>,
}

#[pymethods]
impl PyOneHotEncoder {
    #[new]
    #[pyo3(signature = (drop_first=false))]
    fn new(drop_first: bool) -> Self {
        Self {
            config: machlearn::OneHotEncoder::new().with_drop_first(drop_first),
            fitted: None,
        }
    }

    /// Learns the sorted set of unique `labels`.
    fn fit(&mut self, labels: Vec<String>) -> PyResult<()> {
        let labels = ndarray::Array1::from_vec(labels);
        self.fitted = Some(self.config.fit(labels.view()).map_err(to_py_err)?);
        Ok(())
    }

    /// Encodes `labels` as one-hot indicator columns.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        labels: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before transform()"))?;
        let labels = ndarray::Array1::from_vec(labels);
        let encoded = fitted.transform(labels.view()).map_err(to_py_err)?;
        Ok(encoded.into_pyarray(py))
    }

    /// Returns the observed classes in sorted order (matching column order).
    #[getter]
    fn classes(&self) -> PyResult<Vec<String>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() before reading classes"))?;
        Ok(fitted.classes().to_vec())
    }
}

/// One-hot encoding of the categorical columns of a 2-D float array.
///
/// Every input column is categorical, and each distinct number in it is one
/// category. Use it in a `ColumnTransformer` to encode only some columns.
///
/// With `handle_unknown="ignore"`, a category not seen during fitting is
/// encoded as all zeros. The default, `"error"`, raises `ValueError`.
#[pyclass(name = "ColumnOneHotEncoder")]
pub struct PyColumnOneHotEncoder {
    config: machlearn::ColumnOneHotEncoder,
    fitted: Option<machlearn::FittedColumnOneHotEncoder>,
}

#[pymethods]
impl PyColumnOneHotEncoder {
    #[new]
    #[pyo3(signature = (drop_first=false, handle_unknown="error"))]
    fn new(drop_first: bool, handle_unknown: &str) -> PyResult<Self> {
        let ignore_unknown = match handle_unknown {
            "error" => false,
            "ignore" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "handle_unknown must be \"error\" or \"ignore\"; received \"{other}\""
                )));
            }
        };
        Ok(Self {
            config: machlearn::ColumnOneHotEncoder::new()
                .with_drop_first(drop_first)
                .with_ignore_unknown(ignore_unknown),
            fitted: None,
        })
    }

    /// Learns the sorted categories of every column of `records`.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Encodes every column of `records` as indicator columns.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = require_fitted(&self.fitted, "transform()")?;
        let encoded = fitted.transform(records.as_array()).map_err(to_py_err)?;
        Ok(encoded.into_pyarray(py))
    }

    /// Fits to `records`, then immediately encodes them.
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.fit(records.clone())?;
        self.transform(py, records)
    }

    /// Returns the sorted categories of each column, matching the order of
    /// the output columns.
    #[getter]
    fn categories<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
        let fitted = require_fitted(&self.fitted, "reading categories")?;
        Ok(fitted
            .categories()
            .iter()
            .map(|categories| PyArray1::from_slice(py, categories))
            .collect())
    }
}

/// Feature-wise scaling to a fixed output range.
#[pyclass(name = "MinMaxScaler")]
pub struct PyMinMaxScaler {
    config: machlearn::MinMaxScaler,
    fitted: Option<machlearn::FittedMinMaxScaler>,
}

impl PyMinMaxScaler {
    fn fitted(&self, action: &str) -> PyResult<&machlearn::FittedMinMaxScaler> {
        self.fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err(format!("call fit() before {action}")))
    }
}

#[pymethods]
impl PyMinMaxScaler {
    #[new]
    #[pyo3(signature = (feature_range=(0.0, 1.0)))]
    fn new(feature_range: (f64, f64)) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::MinMaxScaler::new(feature_range.0, feature_range.1)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Learns the minimum and maximum of every feature in `records`.
    fn fit(&mut self, records: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        self.fitted = Some(self.config.fit(records.as_array()).map_err(to_py_err)?);
        Ok(())
    }

    /// Applies the learned scaling to `records`.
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

    /// Maps scaled `records` back to the original feature values.
    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let restored = self
            .fitted("inverse_transform()")?
            .inverse_transform(records.as_array())
            .map_err(to_py_err)?;
        Ok(restored.into_pyarray(py))
    }

    /// Returns the smallest value of every feature seen during fitting.
    #[getter]
    fn data_min<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted("reading data_min")?;
        Ok(fitted.data_min().clone().into_pyarray(py))
    }

    /// Returns the largest value of every feature seen during fitting.
    #[getter]
    fn data_max<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted("reading data_max")?;
        Ok(fitted.data_max().clone().into_pyarray(py))
    }
}
