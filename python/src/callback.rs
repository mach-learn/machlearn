//! Adapters that let MachLearn's generic model-selection functions call back
//! into Python for the estimator and the scorer.
//!
//! The Rust functions are generic over an estimator type and a scorer
//! closure. [`Estimator`] fills the first role for any Python object with
//! `fit` and `predict`, so folds, ranking, and validation stay in Rust.

use std::cell::RefCell;
use std::marker::PhantomData;

use machlearn::{Dataset, DatasetWithMissing, Fit, FitWeighted, MlError, Predict, Samples};
use ndarray::{Array1, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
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

/// Data a Python estimator can be trained on.
pub trait FitData: Samples<Target: Target> {
    /// Builds the positional arguments for an estimator's `fit`.
    fn fit_arguments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>>;
}

impl<T: Target> FitData for Dataset<T> {
    fn fit_arguments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        T::fit_arguments(py, self.records(), self.targets())
    }
}

/// A Python `Dataset` cannot hold missing values, so the estimator receives
/// records and targets, whatever their type.
impl<T: Target> FitData for DatasetWithMissing<T> {
    fn fit_arguments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        (self.records().to_pyarray(py), self.targets().to_pyarray(py)).into_pyobject(py)
    }
}

/// Builds and trains a new Python estimator for every fit.
pub struct Estimator<'a, 'py> {
    pub factory: &'a Bound<'py, PyAny>,
    pub parameters: Option<Bound<'py, PyDict>>,
    pub response: Response,
    pub exceptions: &'a Exceptions,
}

impl<'a, 'py> Estimator<'a, 'py> {
    fn fit_model<Data: FitData>(
        &self,
        dataset: &Data,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> machlearn::Result<Model<'a, 'py, Data::Target>> {
        let py = self.factory.py();
        let fit = || {
            let model = self.factory.call((), self.parameters.as_ref())?;
            let arguments = dataset.fit_arguments(py)?;
            call_fit(&model, arguments, weights)?;
            Ok(model)
        };
        let model = self.exceptions.record(fit())?;
        Ok(Model::new(model, self.response, self.exceptions))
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

impl<'a, 'py, Data: FitData> Fit<&Data, ()> for Estimator<'a, 'py> {
    type Fitted = Model<'a, 'py, Data::Target>;

    fn fit(&self, dataset: &Data, (): ()) -> machlearn::Result<Self::Fitted> {
        self.fit_model(dataset, None)
    }
}

impl<Data: FitData> FitWeighted<&Data, ()> for Estimator<'_, '_> {
    fn fit_weighted(
        &self,
        dataset: &Data,
        (): (),
        weights: ArrayView1<'_, f64>,
    ) -> machlearn::Result<Self::Fitted> {
        self.fit_model(dataset, Some(weights))
    }
}

/// What a scorer compares the actual targets with.
#[derive(Clone, Copy)]
pub enum Response {
    /// The output of `predict`.
    Predictions,
    /// The output of `predict_proba`, and the class of every column.
    Probabilities,
}

/// The arguments a scorer receives after the actual targets.
///
/// The Rust functions hand a model's output to the scorer as it is, so the
/// output is one element holding the Python objects for all rows.
pub struct Predicted<'py>(Vec<Bound<'py, PyAny>>);

/// A trained Python estimator for targets of type `T`.
pub struct Model<'a, 'py, T> {
    model: Bound<'py, PyAny>,
    response: Response,
    exceptions: &'a Exceptions,
    target: PhantomData<T>,
}

impl<'a, 'py, T: Target> Model<'a, 'py, T> {
    fn new(model: Bound<'py, PyAny>, response: Response, exceptions: &'a Exceptions) -> Self {
        Self {
            model,
            response,
            exceptions,
            target: PhantomData,
        }
    }

    /// Wraps a model trained elsewhere, for targets of the dataset's type.
    pub fn trained_on<Data: Samples<Target = T>>(
        _: &Data,
        model: Bound<'py, PyAny>,
        response: Response,
        exceptions: &'a Exceptions,
    ) -> Self {
        Self::new(model, response, exceptions)
    }

    fn respond(&self, records: ArrayView2<'_, f64>) -> PyResult<Predicted<'py>> {
        let records = records.to_pyarray(self.model.py());
        match self.response {
            Response::Predictions => {
                let predictions = self.model.call_method1("predict", (records,))?;
                if predictions.extract::<PyReadonlyArray1<'_, T>>().is_err() {
                    return Err(PyTypeError::new_err(
                        "predict() must return a one-dimensional numpy array of the same type \
                         as the targets",
                    ));
                }
                Ok(Predicted(vec![predictions]))
            }
            Response::Probabilities => {
                let probabilities = self.model.call_method1("predict_proba", (records,))?;
                if probabilities
                    .extract::<PyReadonlyArray2<'_, f64>>()
                    .is_err()
                {
                    return Err(PyTypeError::new_err(
                        "predict_proba() must return a two-dimensional numpy array of float64",
                    ));
                }
                let classes = class_labels(&self.model)?.into_any();
                Ok(Predicted(vec![probabilities, classes]))
            }
        }
    }
}

/// Reads a trained classifier's class labels, which are its `classes`
/// attribute, or `classes_` as in scikit-learn.
pub fn class_labels<'py>(model: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let classes = match model.getattr_opt("classes_")? {
        Some(classes) => classes,
        None => model.getattr("classes")?,
    };
    if let Ok(classes) = classes.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(classes.as_array().to_pyarray(model.py()));
    }
    let classes: Vec<i64> = classes.extract().map_err(|_| {
        PyTypeError::new_err("an estimator's classes must be a sequence of integer class labels")
    })?;
    Ok(classes.into_pyarray(model.py()))
}

impl<'py, T: Target> Predict<ArrayView2<'_, f64>> for Model<'_, 'py, T> {
    type Output = Array1<Predicted<'py>>;

    fn predict(&self, records: ArrayView2<'_, f64>) -> machlearn::Result<Self::Output> {
        let predicted = self.exceptions.record(self.respond(records))?;
        Ok(Array1::from_vec(vec![predicted]))
    }
}

/// A Python callable that scores predictions.
pub struct Scorer<'a, 'py> {
    pub function: &'a Bound<'py, PyAny>,
    pub exceptions: &'a Exceptions,
}

impl<'py> Scorer<'_, 'py> {
    /// Calls the scorer with the actual targets and the model's response,
    /// plus `sample_weight` when there are weights.
    pub fn score<T: Target>(
        &self,
        actual: ArrayView1<'_, T>,
        predicted: ArrayView1<'_, Predicted<'py>>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> machlearn::Result<f64> {
        let py = self.function.py();
        let score = || {
            let keywords = PyDict::new(py);
            if let Some(weights) = weights {
                keywords.set_item("sample_weight", weights.to_pyarray(py))?;
            }
            let mut arguments = vec![actual.to_pyarray(py).into_any()];
            for Predicted(response) in &predicted {
                arguments.extend(response.iter().cloned());
            }
            let arguments = PyTuple::new(py, arguments)?;
            self.function.call(arguments, Some(&keywords))?.extract()
        };
        self.exceptions.record(score())
    }
}
