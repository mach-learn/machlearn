//! Adapters that let MachLearn's generic model-selection functions call back
//! into Python for the estimator and the scorer.
//!
//! The Rust functions are generic over an estimator type and a scorer
//! closure. [`Estimator`] fills the first role for any Python object with
//! `fit` and `predict`, so folds, ranking, and validation stay in Rust.

use std::cell::RefCell;
use std::marker::PhantomData;

use machlearn::{Dataset, Fit, FitWeighted, MlError, Predict};
use ndarray::{Array1, ArrayView1, ArrayView2};
use numpy::{PyReadonlyArray1, ToPyArray};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::dataset::PyDataset;
use crate::error::to_py_err;

/// A target type the bound estimators can be trained on.
pub trait Target: numpy::Element + Copy {
    /// Builds the positional arguments for an estimator's `fit`: a `Dataset`
    /// for continuous targets, or records and targets for class labels.
    fn fit_arguments<'py>(
        py: Python<'py>,
        records: ArrayView2<'_, f64>,
        targets: ArrayView1<'_, Self>,
    ) -> PyResult<Bound<'py, PyTuple>>;

    /// Splits rows into folds that keep each class's proportions.
    fn stratify(
        splitter: machlearn::StratifiedKFold,
        targets: &[Self],
    ) -> PyResult<Vec<machlearn::Fold>>;
}

impl Target for f64 {
    fn fit_arguments<'py>(
        py: Python<'py>,
        records: ArrayView2<'_, f64>,
        targets: ArrayView1<'_, Self>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let inner = Dataset::new(records.to_owned(), targets.to_owned()).map_err(to_py_err)?;
        (PyDataset { inner },).into_pyobject(py)
    }

    fn stratify(_: machlearn::StratifiedKFold, _: &[Self]) -> PyResult<Vec<machlearn::Fold>> {
        Err(PyValueError::new_err(
            "StratifiedKFold needs integer class targets; use KFold for continuous targets",
        ))
    }
}

impl Target for i64 {
    fn fit_arguments<'py>(
        py: Python<'py>,
        records: ArrayView2<'_, f64>,
        targets: ArrayView1<'_, Self>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        (records.to_pyarray(py), targets.to_pyarray(py)).into_pyobject(py)
    }

    fn stratify(
        splitter: machlearn::StratifiedKFold,
        targets: &[Self],
    ) -> PyResult<Vec<machlearn::Fold>> {
        splitter.split(targets).map_err(to_py_err)
    }
}

/// Targets whose numpy type decides how an estimator is trained.
pub enum Targets {
    Continuous(Array1<f64>),
    Classes(Array1<i64>),
}

impl<'py> FromPyObject<'_, 'py> for Targets {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(classes) = object.extract::<PyReadonlyArray1<'_, i64>>() {
            return Ok(Self::Classes(classes.as_array().to_owned()));
        }
        if let Ok(continuous) = object.extract::<PyReadonlyArray1<'_, f64>>() {
            return Ok(Self::Continuous(continuous.as_array().to_owned()));
        }
        Err(PyTypeError::new_err(
            "targets must be a one-dimensional numpy array of int64 class labels \
             or float64 values",
        ))
    }
}

/// Holds on to a Python exception while it passes through Rust code that can
/// only report an [`MlError`].
#[derive(Default)]
pub struct Exceptions {
    raised: RefCell<Option<PyErr>>,
}

impl Exceptions {
    /// Stores a Python error and returns a stand-in that stops the Rust
    /// caller. [`Self::finish`] swaps the original error back in, so the
    /// choice of stand-in is never visible.
    pub fn record<T>(&self, result: PyResult<T>) -> machlearn::Result<T> {
        result.map_err(|error| {
            *self.raised.borrow_mut() = Some(error);
            MlError::EmptyCurvePoints
        })
    }

    /// Converts a finished Rust result, preferring a recorded Python error.
    pub fn finish<T>(&self, result: machlearn::Result<T>) -> PyResult<T> {
        match self.raised.take() {
            Some(error) => Err(error),
            None => result.map_err(to_py_err),
        }
    }
}

/// Builds and trains a new Python estimator for every fit.
pub struct Estimator<'a, 'py> {
    pub factory: &'a Bound<'py, PyAny>,
    pub parameters: Option<Bound<'py, PyDict>>,
    pub exceptions: &'a Exceptions,
}

impl<'a, 'py> Estimator<'a, 'py> {
    fn fit_model<T: Target>(
        &self,
        dataset: &Dataset<T>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> machlearn::Result<Model<'a, 'py, T>> {
        let py = self.factory.py();
        let fit = || {
            let model = self.factory.call((), self.parameters.as_ref())?;
            let arguments = T::fit_arguments(py, dataset.records(), dataset.targets())?;
            call_fit(&model, arguments, weights)?;
            Ok(model)
        };
        Ok(Model {
            model: self.exceptions.record(fit())?,
            exceptions: self.exceptions,
            target: PhantomData,
        })
    }
}

/// Calls `model.fit`, passing `sample_weight` only when there are weights, so
/// that estimators without that argument work too.
pub fn call_fit<'py>(
    model: &Bound<'py, PyAny>,
    arguments: Bound<'py, PyTuple>,
    weights: Option<ArrayView1<'_, f64>>,
) -> PyResult<()> {
    let py = model.py();
    let keywords = PyDict::new(py);
    if let Some(weights) = weights {
        keywords.set_item("sample_weight", weights.to_pyarray(py))?;
    }
    model.call_method("fit", arguments, Some(&keywords))?;
    Ok(())
}

impl<'a, 'py, T: Target> Fit<&Dataset<T>, ()> for Estimator<'a, 'py> {
    type Fitted = Model<'a, 'py, T>;

    fn fit(&self, dataset: &Dataset<T>, (): ()) -> machlearn::Result<Self::Fitted> {
        self.fit_model(dataset, None)
    }
}

impl<T: Target> FitWeighted<&Dataset<T>, ()> for Estimator<'_, '_> {
    fn fit_weighted(
        &self,
        dataset: &Dataset<T>,
        (): (),
        weights: ArrayView1<'_, f64>,
    ) -> machlearn::Result<Self::Fitted> {
        self.fit_model(dataset, Some(weights))
    }
}

/// A trained Python estimator that predicts targets of type `T`.
pub struct Model<'a, 'py, T> {
    model: Bound<'py, PyAny>,
    exceptions: &'a Exceptions,
    target: PhantomData<T>,
}

impl<'a, 'py, T> Model<'a, 'py, T> {
    pub fn new(model: Bound<'py, PyAny>, exceptions: &'a Exceptions) -> Self {
        Self {
            model,
            exceptions,
            target: PhantomData,
        }
    }
}

impl<T: Target> Predict<ArrayView2<'_, f64>> for Model<'_, '_, T> {
    type Output = Array1<T>;

    fn predict(&self, records: ArrayView2<'_, f64>) -> machlearn::Result<Self::Output> {
        let predict = || {
            let records = records.to_pyarray(self.model.py());
            let predictions = self.model.call_method1("predict", (records,))?;
            let predictions: PyReadonlyArray1<'_, T> = predictions.extract().map_err(|_| {
                PyTypeError::new_err(
                    "predict() must return a one-dimensional numpy array of the same type \
                     as the targets",
                )
            })?;
            Ok(predictions.as_array().to_owned())
        };
        self.exceptions.record(predict())
    }
}

/// A Python callable that scores predictions.
pub struct Scorer<'a, 'py> {
    pub function: &'a Bound<'py, PyAny>,
    pub exceptions: &'a Exceptions,
}

impl Scorer<'_, '_> {
    /// Calls the scorer with `(actual, predicted)`, plus `sample_weight` when
    /// there are weights.
    pub fn score<T: Target>(
        &self,
        actual: ArrayView1<'_, T>,
        predicted: ArrayView1<'_, T>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> machlearn::Result<f64> {
        let py = self.function.py();
        let score = || {
            let keywords = PyDict::new(py);
            if let Some(weights) = weights {
                keywords.set_item("sample_weight", weights.to_pyarray(py))?;
            }
            let arguments = (actual.to_pyarray(py), predicted.to_pyarray(py));
            self.function.call(arguments, Some(&keywords))?.extract()
        };
        self.exceptions.record(score())
    }
}
