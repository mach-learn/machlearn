use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::dataset::PyDataset;
use crate::error::{require_fitted, to_py_err};
use crate::options::{MaxFeatures, parse_class_weight, parse_max_features};

/// CART-style decision-tree regression.
#[pyclass(name = "DecisionTreeRegressor")]
pub struct PyDecisionTreeRegressor {
    config: machlearn::DecisionTreeRegressor,
    fitted: Option<machlearn::FittedDecisionTreeRegressor>,
}

#[pymethods]
impl PyDecisionTreeRegressor {
    #[new]
    #[pyo3(signature = (max_depth=None, *, min_samples_split=2, min_samples_leaf=1))]
    fn new(
        max_depth: Option<usize>,
        min_samples_split: usize,
        min_samples_leaf: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::DecisionTreeRegressor::new()
                .with_max_depth(max_depth)
                .with_min_samples_split(min_samples_split)
                .map_err(to_py_err)?
                .with_min_samples_leaf(min_samples_leaf)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the tree to `dataset`.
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

    /// Returns how much each feature reduced impurity, normalized to sum to
    /// one. Every importance is zero when no split was made.
    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("call fit() before reading feature_importances")
        })?;
        Ok(fitted.feature_importances().into_pyarray(py))
    }
}

/// CART-style decision-tree classification.
///
/// `fit` takes raw `records`/integer `targets` arrays rather than a
/// `Dataset`, for the same reason as `LogisticRegression`:
/// `machlearn::DecisionTreeClassifier::fit` requires a label type
/// implementing `Ord`, which `f64` does not.
#[pyclass(name = "DecisionTreeClassifier")]
pub struct PyDecisionTreeClassifier {
    config: machlearn::DecisionTreeClassifier,
    fitted: Option<machlearn::FittedDecisionTreeClassifier<i64>>,
}

#[pymethods]
impl PyDecisionTreeClassifier {
    #[new]
    #[pyo3(signature = (max_depth=None, class_weight=None, *, min_samples_split=2, min_samples_leaf=1))]
    fn new(
        max_depth: Option<usize>,
        class_weight: Option<&str>,
        min_samples_split: usize,
        min_samples_leaf: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::DecisionTreeClassifier::new()
                .with_max_depth(max_depth)
                .with_class_weight(parse_class_weight(class_weight)?)
                .with_min_samples_split(min_samples_split)
                .map_err(to_py_err)?
                .with_min_samples_leaf(min_samples_leaf)
                .map_err(to_py_err)?,
            fitted: None,
        })
    }

    /// Fits the tree to `records` and integer `targets`.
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

    /// Returns how much each feature reduced impurity, normalized to sum to
    /// one. Every importance is zero when no split was made.
    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("call fit() before reading feature_importances")
        })?;
        Ok(fitted.feature_importances().into_pyarray(py))
    }

    /// Predicts one probability column per class, in `classes` order: the
    /// weighted share of each class in the leaf a row reaches.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = require_fitted(&self.fitted, "predict_proba()")?;
        let probabilities = fitted
            .predict_probabilities(records.as_array())
            .map_err(to_py_err)?;
        Ok(probabilities.into_pyarray(py))
    }

    /// Returns the observed classes in sorted order (matching the column
    /// order of `predict_proba`).
    #[getter]
    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = require_fitted(&self.fitted, "reading classes")?;
        let classes = ndarray::Array1::from_vec(fitted.classes().to_vec());
        Ok(classes.into_pyarray(py))
    }
}

/// Bootstrap-aggregated random forest regression.
#[pyclass(name = "RandomForestRegressor")]
pub struct PyRandomForestRegressor {
    config: machlearn::RandomForestRegressor,
    fitted: Option<machlearn::FittedRandomForestRegressor>,
}

#[pymethods]
impl PyRandomForestRegressor {
    #[new]
    #[pyo3(signature = (n_estimators=100, max_depth=None, *, min_samples_split=2, min_samples_leaf=1, max_features=None, seed=42))]
    fn new(
        n_estimators: usize,
        max_depth: Option<usize>,
        min_samples_split: usize,
        min_samples_leaf: usize,
        max_features: Option<MaxFeatures>,
        seed: u64,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::RandomForestRegressor::new()
                .with_n_estimators(n_estimators)
                .map_err(to_py_err)?
                .with_max_depth(max_depth)
                .with_min_samples_split(min_samples_split)
                .map_err(to_py_err)?
                .with_min_samples_leaf(min_samples_leaf)
                .map_err(to_py_err)?
                .with_max_features(parse_max_features(max_features)?)
                .map_err(to_py_err)?
                .with_seed(seed),
            fitted: None,
        })
    }

    /// Fits the forest to `dataset`.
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

    /// Returns how much each feature reduced impurity, normalized to sum to
    /// one. Every importance is zero when no split was made.
    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("call fit() before reading feature_importances")
        })?;
        Ok(fitted.feature_importances().into_pyarray(py))
    }
}

/// Bootstrap-aggregated random forest classification.
///
/// Same raw-array `fit` shape as `DecisionTreeClassifier`, for the same
/// `Ord`-bound reason.
#[pyclass(name = "RandomForestClassifier")]
pub struct PyRandomForestClassifier {
    config: machlearn::RandomForestClassifier,
    fitted: Option<machlearn::FittedRandomForestClassifier<i64>>,
}

#[pymethods]
impl PyRandomForestClassifier {
    #[new]
    #[pyo3(signature = (n_estimators=100, max_depth=None, class_weight=None, *, min_samples_split=2, min_samples_leaf=1, max_features=Some(MaxFeatures::Rule("sqrt".into())), seed=42))]
    fn new(
        n_estimators: usize,
        max_depth: Option<usize>,
        class_weight: Option<&str>,
        min_samples_split: usize,
        min_samples_leaf: usize,
        max_features: Option<MaxFeatures>,
        seed: u64,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::RandomForestClassifier::new()
                .with_n_estimators(n_estimators)
                .map_err(to_py_err)?
                .with_max_depth(max_depth)
                .with_class_weight(parse_class_weight(class_weight)?)
                .with_min_samples_split(min_samples_split)
                .map_err(to_py_err)?
                .with_min_samples_leaf(min_samples_leaf)
                .map_err(to_py_err)?
                .with_max_features(parse_max_features(max_features)?)
                .map_err(to_py_err)?
                .with_seed(seed),
            fitted: None,
        })
    }

    /// Fits the forest to `records` and integer `targets`.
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

    /// Returns how much each feature reduced impurity, normalized to sum to
    /// one. Every importance is zero when no split was made.
    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fitted = self.fitted.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("call fit() before reading feature_importances")
        })?;
        Ok(fitted.feature_importances().into_pyarray(py))
    }

    /// Predicts one probability column per class, in `classes` order.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = require_fitted(&self.fitted, "predict_proba()")?;
        let probabilities = fitted
            .predict_probabilities(records.as_array())
            .map_err(to_py_err)?;
        Ok(probabilities.into_pyarray(py))
    }

    /// Returns the observed classes in sorted order (matching the column
    /// order of `predict_proba`).
    #[getter]
    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let fitted = require_fitted(&self.fitted, "reading classes")?;
        let classes = ndarray::Array1::from_vec(fitted.classes().to_vec());
        Ok(classes.into_pyarray(py))
    }
}
