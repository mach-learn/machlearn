use ndarray::{Array1, Array2, Axis};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::callback::{Target, Targets, call_fit, class_labels};
use crate::dataset::PyDataset;
use crate::error::to_py_err;

/// Transformers applied in order, optionally followed by an estimator.
///
/// Each step needs `fit_transform(records)` and `transform(records)`. Fitting
/// trains every step on the previous step's output, so when a pipeline is
/// cross-validated nothing is learned from the test rows.
///
/// Like the Rust pipeline, only the final estimator uses sample weights;
/// rows with a weight of zero are ignored throughout.
#[pyclass(name = "Pipeline")]
pub struct PyPipeline {
    steps: Vec<Py<PyAny>>,
    estimator: Option<Py<PyAny>>,
}

/// Training input: a `Dataset`, or records with separate targets.
#[derive(FromPyObject)]
enum TrainingData<'py> {
    Dataset(PyRef<'py, PyDataset>),
    Records(PyReadonlyArray2<'py, f64>),
}

fn require_methods(object: &Bound<'_, PyAny>, role: &str, methods: [&str; 2]) -> PyResult<()> {
    for method in methods {
        if !object.hasattr(method)? {
            return Err(PyTypeError::new_err(format!(
                "{role} must have a {method}() method; received {}",
                object.repr()?
            )));
        }
    }
    Ok(())
}

impl PyPipeline {
    fn fit_steps<'py>(
        &self,
        py: Python<'py>,
        records: &Array2<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut current = records.to_pyarray(py).into_any();
        for step in &self.steps {
            current = step.bind(py).call_method1("fit_transform", (current,))?;
        }
        Ok(current)
    }

    fn apply_steps<'py>(&self, records: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyAny>> {
        let mut current = records.as_any().clone();
        for step in &self.steps {
            current = step
                .bind(current.py())
                .call_method1("transform", (&current,))?;
        }
        Ok(current)
    }

    fn call_estimator<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        records: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let estimator = self.estimator.as_ref().ok_or_else(|| {
            PyTypeError::new_err(format!("{method}() needs a pipeline with an estimator"))
        })?;
        let transformed = self.apply_steps(records)?;
        estimator.bind(py).call_method1(method, (transformed,))
    }
}

fn fit_estimator<T: Target>(
    estimator: &Bound<'_, PyAny>,
    transformed: &Bound<'_, PyAny>,
    targets: &Array1<T>,
    weights: Option<&Array1<f64>>,
) -> PyResult<()> {
    let transformed: PyReadonlyArray2<'_, f64> = transformed.extract()?;
    let arguments = T::fit_arguments(estimator.py(), transformed.as_array(), targets.view())?;
    call_fit(estimator, arguments, weights.map(|weights| weights.view()))
}

#[pymethods]
impl PyPipeline {
    #[new]
    #[pyo3(signature = (steps, estimator=None))]
    fn new(steps: Vec<Bound<'_, PyAny>>, estimator: Option<Bound<'_, PyAny>>) -> PyResult<Self> {
        for step in &steps {
            require_methods(step, "every pipeline step", ["fit_transform", "transform"])?;
        }
        if let Some(estimator) = &estimator {
            require_methods(estimator, "the pipeline's estimator", ["fit", "predict"])?;
        }
        Ok(Self {
            steps: steps.into_iter().map(Bound::unbind).collect(),
            estimator: estimator.map(Bound::unbind),
        })
    }

    /// Fits every step, then the estimator on the transformed records.
    ///
    /// `data` is a `Dataset`, or a record array with `targets` given
    /// separately. Only a record array may hold missing values for a
    /// `SimpleImputer` step to fill in. Integer `targets` train a classifier
    /// and float `targets` a regressor.
    #[pyo3(signature = (data, targets=None, sample_weight=None))]
    fn fit(
        &self,
        py: Python<'_>,
        data: TrainingData<'_>,
        targets: Option<Targets>,
        sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let (mut records, mut targets) = match data {
            TrainingData::Dataset(dataset) => {
                if targets.is_some() {
                    return Err(PyValueError::new_err(
                        "targets must not be given with a Dataset, which has its own",
                    ));
                }
                let targets = dataset.inner.targets().to_owned();
                (
                    dataset.inner.records().to_owned(),
                    Some(Targets::Continuous(targets)),
                )
            }
            TrainingData::Records(records) => (records.as_array().to_owned(), targets),
        };
        if self.estimator.is_some() && targets.is_none() {
            return Err(PyValueError::new_err(
                "a pipeline with an estimator needs targets to fit",
            ));
        }
        let target_count = match &targets {
            Some(Targets::Continuous(targets)) => targets.len(),
            Some(Targets::Classes(targets)) => targets.len(),
            None => records.nrows(),
        };
        if target_count != records.nrows() {
            return Err(PyValueError::new_err(format!(
                "received {} rows but {target_count} targets",
                records.nrows()
            )));
        }

        let mut weights = sample_weight.map(|weights| weights.as_array().to_owned());
        if let Some(all) = weights.take() {
            machlearn::core::validate_sample_weights(all.view(), records.nrows())
                .map_err(to_py_err)?;
            let kept: Vec<usize> = (0..all.len()).filter(|&row| all[row] > 0.0).collect();
            records = records.select(Axis(0), &kept);
            targets = targets.map(|targets| match targets {
                Targets::Continuous(targets) => Targets::Continuous(targets.select(Axis(0), &kept)),
                Targets::Classes(targets) => Targets::Classes(targets.select(Axis(0), &kept)),
            });
            weights = Some(all.select(Axis(0), &kept));
        }

        let transformed = self.fit_steps(py, &records)?;
        let Some(estimator) = &self.estimator else {
            return Ok(());
        };
        let estimator = estimator.bind(py);
        match &targets {
            Some(Targets::Continuous(targets)) => {
                fit_estimator(estimator, &transformed, targets, weights.as_ref())
            }
            Some(Targets::Classes(targets)) => {
                fit_estimator(estimator, &transformed, targets, weights.as_ref())
            }
            None => Ok(()),
        }
    }

    /// Applies every fitted step to `records`, without the estimator.
    fn transform<'py>(&self, records: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyAny>> {
        self.apply_steps(records)
    }

    /// Fits every step to `records` and returns the transformed records. Only
    /// for a pipeline without an estimator.
    fn fit_transform<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.estimator.is_some() {
            return Err(PyTypeError::new_err(
                "fit_transform() needs a pipeline without an estimator; call fit() instead",
            ));
        }
        self.fit_steps(py, &records.as_array().to_owned())
    }

    /// Transforms `records`, then predicts with the estimator.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.call_estimator(py, "predict", records)
    }

    /// Transforms `records`, then predicts class probabilities with the
    /// estimator.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        records: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.call_estimator(py, "predict_proba", records)
    }

    /// Returns the estimator's class labels (matching the column order of
    /// `predict_proba`).
    #[getter]
    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let estimator = self.estimator.as_ref().ok_or_else(|| {
            PyAttributeError::new_err("classes needs a pipeline with an estimator")
        })?;
        class_labels(estimator.bind(py))
    }

    /// Returns the transformer steps, in order.
    #[getter]
    fn steps(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        self.steps.iter().map(|step| step.clone_ref(py)).collect()
    }

    /// Returns the final estimator, if there is one.
    #[getter]
    fn estimator(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.estimator
            .as_ref()
            .map(|estimator| estimator.clone_ref(py))
    }
}
