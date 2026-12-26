use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::dataset::PyDataset;
use crate::error::to_py_err;
use crate::options::parse_class_weight;

/// Gradient-boosted decision-tree regression.
#[pyclass(name = "GradientBoostingRegressor")]
pub struct PyGradientBoostingRegressor {
    config: machlearn::GradientBoostingRegressor,
    fitted: Option<machlearn::FittedGradientBoostingRegressor>,
}

#[pymethods]
impl PyGradientBoostingRegressor {
    #[new]
    #[pyo3(signature = (n_estimators=100, learning_rate=0.1, max_depth=Some(3), *, min_samples_split=2, min_samples_leaf=1))]
    fn new(
        n_estimators: usize,
        learning_rate: f64,
        max_depth: Option<usize>,
        min_samples_split: usize,
        min_samples_leaf: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::GradientBoostingRegressor::new()
                .with_n_estimators(n_estimators)
                .map_err(to_py_err)?
                .with_learning_rate(learning_rate)
                .map_err(to_py_err)?
                .with_max_depth(max_depth)
                .with_min_samples_split(min_samples_split)
                .map_err(to_py_err)?
                .with_min_samples_leaf(min_samples_leaf)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the ensemble to `dataset`.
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
}

/// Gradient-boosted decision-tree classification (binary).
///
/// `fit` takes raw `records`/integer `targets` arrays rather than a
/// `Dataset`, for the same reason as `LogisticRegression`: it requires a
/// label type implementing `Ord`, which `f64` does not.
#[pyclass(name = "GradientBoostingClassifier")]
pub struct PyGradientBoostingClassifier {
    config: machlearn::GradientBoostingClassifier,
    fitted: Option<machlearn::FittedGradientBoostingClassifier<i64>>,
}

#[pymethods]
impl PyGradientBoostingClassifier {
    #[new]
    #[pyo3(signature = (n_estimators=100, learning_rate=0.1, max_depth=Some(3), class_weight=None, *, min_samples_split=2, min_samples_leaf=1))]
    fn new(
        n_estimators: usize,
        learning_rate: f64,
        max_depth: Option<usize>,
        class_weight: Option<&str>,
        min_samples_split: usize,
        min_samples_leaf: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::GradientBoostingClassifier::new()
                .with_n_estimators(n_estimators)
                .map_err(to_py_err)?
                .with_learning_rate(learning_rate)
                .map_err(to_py_err)?
                .with_max_depth(max_depth)
                .with_class_weight(parse_class_weight(class_weight)?)
                .with_min_samples_split(min_samples_split)
                .map_err(to_py_err)?
                .with_min_samples_leaf(min_samples_leaf)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the ensemble to `records` and integer `targets` (exactly two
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
}

/// Gradient-boosted decision-tree classification for three or more classes.
///
/// `fit` takes raw `records`/integer `targets` arrays rather than a
/// `Dataset`, for the same reason as `LogisticRegression`: it requires a
/// label type implementing `Ord`, which `f64` does not.
#[pyclass(name = "MulticlassGradientBoostingClassifier")]
pub struct PyMulticlassGradientBoostingClassifier {
    config: machlearn::MulticlassGradientBoostingClassifier,
    fitted: Option<machlearn::FittedMulticlassGradientBoostingClassifier<i64>>,
}

#[pymethods]
impl PyMulticlassGradientBoostingClassifier {
    #[new]
    #[pyo3(signature = (n_estimators=100, learning_rate=0.1, max_depth=Some(3), class_weight=None, *, min_samples_split=2, min_samples_leaf=1))]
    fn new(
        n_estimators: usize,
        learning_rate: f64,
        max_depth: Option<usize>,
        class_weight: Option<&str>,
        min_samples_split: usize,
        min_samples_leaf: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::MulticlassGradientBoostingClassifier::new()
                .with_n_estimators(n_estimators)
                .map_err(to_py_err)?
                .with_learning_rate(learning_rate)
                .map_err(to_py_err)?
                .with_max_depth(max_depth)
                .with_class_weight(parse_class_weight(class_weight)?)
                .with_min_samples_split(min_samples_split)
                .map_err(to_py_err)?
                .with_min_samples_leaf(min_samples_leaf)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the ensemble to `records` and integer `targets` (at least
    /// three distinct values).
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

    /// Predicts one probability column per class, in `classes`
    /// order.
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

    /// Returns the observed classes in sorted order.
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

/// `AdaBoost` classification (binary).
///
/// Same raw-array `fit` shape as `GradientBoostingClassifier`, for the same
/// `Ord`-bound reason.
#[pyclass(name = "AdaBoostClassifier")]
pub struct PyAdaBoostClassifier {
    config: machlearn::AdaBoostClassifier,
    fitted: Option<machlearn::FittedAdaBoostClassifier<i64>>,
}

#[pymethods]
impl PyAdaBoostClassifier {
    #[new]
    #[pyo3(signature = (n_estimators=50, learning_rate=1.0, class_weight=None, *, max_depth=Some(1), min_samples_split=2, min_samples_leaf=1))]
    fn new(
        n_estimators: usize,
        learning_rate: f64,
        class_weight: Option<&str>,
        max_depth: Option<usize>,
        min_samples_split: usize,
        min_samples_leaf: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::AdaBoostClassifier::new()
                .with_n_estimators(n_estimators)
                .map_err(to_py_err)?
                .with_learning_rate(learning_rate)
                .map_err(to_py_err)?
                .with_class_weight(parse_class_weight(class_weight)?)
                .with_max_depth(max_depth)
                .with_min_samples_split(min_samples_split)
                .map_err(to_py_err)?
                .with_min_samples_leaf(min_samples_leaf)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the ensemble to `records` and integer `targets` (exactly two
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
}
