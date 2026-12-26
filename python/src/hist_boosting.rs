//! Histogram-based gradient boosting.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;

use crate::dataset::PyDataset;
use crate::error::to_py_err;
use crate::options::parse_class_weight;

/// Applies the options both estimators share to a Rust estimator.
macro_rules! configure {
    ($config:expr, $options:expr) => {{
        let options = $options;
        let early_stopping = machlearn::EarlyStopping::new()
            .with_validation_fraction(options.validation_fraction)
            .map_err(to_py_err)?
            .with_patience(options.patience)
            .map_err(to_py_err)?
            .with_tolerance(options.tolerance)
            .map_err(to_py_err)?;
        $config
            .with_max_iterations(options.max_iterations)
            .map_err(to_py_err)?
            .with_learning_rate(options.learning_rate)
            .map_err(to_py_err)?
            .with_max_leaf_nodes(options.max_leaf_nodes)
            .map_err(to_py_err)?
            .with_max_depth(options.max_depth)
            .with_min_samples_leaf(options.min_samples_leaf)
            .map_err(to_py_err)?
            .with_l2_regularization(options.l2_regularization)
            .map_err(to_py_err)?
            .with_max_bins(options.max_bins)
            .map_err(to_py_err)?
            .with_early_stopping(options.early_stopping.then_some(early_stopping))
            .with_seed(options.seed)
    }};
}

struct Options {
    max_iterations: usize,
    learning_rate: f64,
    max_leaf_nodes: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    l2_regularization: f64,
    max_bins: usize,
    early_stopping: bool,
    validation_fraction: f64,
    patience: usize,
    tolerance: f64,
    seed: u64,
}

/// Histogram-based gradient-boosted regression. `NaN` marks a missing value.
///
/// `fit` takes a `Dataset`, or `records` and `targets` when the records have
/// missing values, which a `Dataset` cannot hold.
#[pyclass(name = "HistGradientBoostingRegressor")]
pub struct PyHistGradientBoostingRegressor {
    config: machlearn::HistGradientBoostingRegressor,
    fitted: Option<machlearn::FittedHistGradientBoostingRegressor>,
}

impl PyHistGradientBoostingRegressor {
    fn fitted(&self) -> PyResult<&machlearn::FittedHistGradientBoostingRegressor> {
        self.fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() first"))
    }
}

/// What `fit` receives first: a `Dataset`, or a feature matrix.
#[derive(FromPyObject)]
pub enum Data<'py> {
    Dataset(PyRef<'py, PyDataset>),
    Records(PyReadonlyArray2<'py, f64>),
}

#[pymethods]
impl PyHistGradientBoostingRegressor {
    #[new]
    #[pyo3(signature = (max_iterations=100, learning_rate=0.1, max_leaf_nodes=31, *, max_depth=None, min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=false, validation_fraction=0.1, patience=10, tolerance=1e-7, seed=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_iterations: usize,
        learning_rate: f64,
        max_leaf_nodes: usize,
        max_depth: Option<usize>,
        min_samples_leaf: usize,
        l2_regularization: f64,
        max_bins: usize,
        early_stopping: bool,
        validation_fraction: f64,
        patience: usize,
        tolerance: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let options = Options {
            max_iterations,
            learning_rate,
            max_leaf_nodes,
            max_depth,
            min_samples_leaf,
            l2_regularization,
            max_bins,
            early_stopping,
            validation_fraction,
            patience,
            tolerance,
            seed,
        };
        Ok(Self {
            config: configure!(machlearn::HistGradientBoostingRegressor::new(), options),
            fitted: None,
        })
    }

    /// Fits the ensemble to a `Dataset`, or to `records` and `targets`.
    #[pyo3(signature = (data, targets=None, *, sample_weight=None))]
    fn fit(
        &mut self,
        data: Data<'_>,
        targets: Option<PyReadonlyArray1<'_, f64>>,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let fitted = match (&data, &targets) {
            (Data::Dataset(dataset), None) => match &sample_weight {
                Some(weights) => self.config.fit_weighted(&dataset.inner, weights.as_array()),
                None => self.config.fit(&dataset.inner),
            },
            (Data::Records(records), Some(targets)) => match &sample_weight {
                Some(weights) => self.config.fit_with_missing_weighted(
                    records.as_array(),
                    targets.as_array(),
                    weights.as_array(),
                ),
                None => self
                    .config
                    .fit_with_missing(records.as_array(), targets.as_array()),
            },
            _ => {
                return Err(PyTypeError::new_err(
                    "fit takes either a Dataset, or records and targets",
                ));
            }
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
        let predictions = self
            .fitted()?
            .predict(records.as_array())
            .map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// The number of boosting iterations that were run.
    #[getter]
    fn n_iterations(&self) -> PyResult<usize> {
        Ok(self.fitted()?.n_iterations())
    }

    /// The mean training loss before the first iteration and after each one.
    #[getter]
    fn training_losses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.fitted()?.training_losses().to_vec().into_pyarray(py))
    }

    /// The validation loss before the first iteration and after each one,
    /// empty without early stopping.
    #[getter]
    fn validation_losses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.fitted()?.validation_losses().to_vec().into_pyarray(py))
    }
}

/// Histogram-based gradient-boosted classification of two or more classes.
/// `NaN` marks a missing value.
///
/// `fit` takes `records` and integer `targets` rather than a `Dataset`.
#[pyclass(name = "HistGradientBoostingClassifier")]
pub struct PyHistGradientBoostingClassifier {
    config: machlearn::HistGradientBoostingClassifier,
    fitted: Option<machlearn::FittedHistGradientBoostingClassifier<i64>>,
}

impl PyHistGradientBoostingClassifier {
    fn fitted(&self) -> PyResult<&machlearn::FittedHistGradientBoostingClassifier<i64>> {
        self.fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("call fit() first"))
    }
}

#[pymethods]
impl PyHistGradientBoostingClassifier {
    #[new]
    #[pyo3(signature = (max_iterations=100, learning_rate=0.1, max_leaf_nodes=31, class_weight=None, *, max_depth=None, min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=false, validation_fraction=0.1, patience=10, tolerance=1e-7, seed=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_iterations: usize,
        learning_rate: f64,
        max_leaf_nodes: usize,
        class_weight: Option<&str>,
        max_depth: Option<usize>,
        min_samples_leaf: usize,
        l2_regularization: f64,
        max_bins: usize,
        early_stopping: bool,
        validation_fraction: f64,
        patience: usize,
        tolerance: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let options = Options {
            max_iterations,
            learning_rate,
            max_leaf_nodes,
            max_depth,
            min_samples_leaf,
            l2_regularization,
            max_bins,
            early_stopping,
            validation_fraction,
            patience,
            tolerance,
            seed,
        };
        Ok(Self {
            config: configure!(machlearn::HistGradientBoostingClassifier::new(), options)
                .with_class_weight(parse_class_weight(class_weight)?),
            fitted: None,
        })
    }

    /// Fits the ensemble to `records` and integer `targets`.
    #[pyo3(signature = (records, targets, sample_weight=None))]
    fn fit(
        &mut self,
        records: PyReadonlyArray2<'_, f64>,
        targets: PyReadonlyArray1<'_, i64>,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let fitted = match sample_weight {
            Some(weights) => self.config.fit_with_missing_weighted(
                records.as_array(),
                targets.as_array(),
                weights.as_array(),
            ),
            None => self
                .config
                .fit_with_missing(records.as_array(), targets.as_array()),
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
        let predictions = self
            .fitted()?
            .predict(records.as_array())
            .map_err(to_py_err)?;
        Ok(predictions.into_pyarray(py))
    }

    /// Predicts one probability column per class, in the order of `classes`.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let probabilities = self
            .fitted()?
            .predict_probabilities(records.as_array())
            .map_err(to_py_err)?;
        Ok(probabilities.into_pyarray(py))
    }

    /// The observed classes in sorted order.
    #[getter]
    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        Ok(self.fitted()?.classes().to_vec().into_pyarray(py))
    }

    /// The number of boosting iterations that were run.
    #[getter]
    fn n_iterations(&self) -> PyResult<usize> {
        Ok(self.fitted()?.n_iterations())
    }

    /// The mean training loss before the first iteration and after each one.
    #[getter]
    fn training_losses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.fitted()?.training_losses().to_vec().into_pyarray(py))
    }

    /// The validation loss before the first iteration and after each one,
    /// empty without early stopping.
    #[getter]
    fn validation_losses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.fitted()?.validation_losses().to_vec().into_pyarray(py))
    }
}
