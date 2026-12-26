use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::dataset::PyDataset;
use crate::error::to_py_err;

/// Splits `dataset` into a train/test pair.
#[pyfunction]
#[pyo3(signature = (dataset, test_fraction, seed=42, shuffle=true))]
pub fn train_test_split(
    dataset: &PyDataset,
    test_fraction: f64,
    seed: u64,
    shuffle: bool,
) -> PyResult<(PyDataset, PyDataset)> {
    let options = machlearn::SplitOptions::new(test_fraction)
        .with_seed(seed)
        .with_shuffle(shuffle);
    let (train, test) = machlearn::train_test_split(&dataset.inner, options).map_err(to_py_err)?;
    Ok((PyDataset { inner: train }, PyDataset { inner: test }))
}

/// One fold's train/test index arrays.
type FoldIndices<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

fn folds_to_py(py: Python<'_>, folds: Vec<machlearn::Fold>) -> Vec<FoldIndices<'_>> {
    folds
        .into_iter()
        .map(|fold| {
            let train: ndarray::Array1<i64> = fold
                .train_indices()
                .iter()
                .map(|&index| index as i64)
                .collect();
            let test: ndarray::Array1<i64> = fold
                .test_indices()
                .iter()
                .map(|&index| index as i64)
                .collect();
            (train.into_pyarray(py), test.into_pyarray(py))
        })
        .collect()
}

/// Ordered K-fold cross-validation index splitting.
#[pyclass(name = "KFold")]
pub struct PyKFold {
    pub(crate) config: machlearn::KFold,
}

#[pymethods]
impl PyKFold {
    #[new]
    #[pyo3(signature = (n_splits, shuffle=false, seed=42))]
    fn new(n_splits: usize, shuffle: bool, seed: u64) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::KFold::new(n_splits)
                .map_err(to_py_err)?
                .with_shuffle(shuffle)
                .with_seed(seed),
        })
    }

    /// Returns `[(train_indices, test_indices), ...]`, one pair per fold,
    /// for a dataset with `n_samples` rows.
    fn split<'py>(&self, py: Python<'py>, n_samples: usize) -> PyResult<Vec<FoldIndices<'py>>> {
        let folds = self.config.split(n_samples).map_err(to_py_err)?;
        Ok(folds_to_py(py, folds))
    }
}

/// Stratified K-fold cross-validation index splitting, preserving each
/// fold's class proportions.
#[pyclass(name = "StratifiedKFold")]
pub struct PyStratifiedKFold {
    pub(crate) config: machlearn::StratifiedKFold,
}

#[pymethods]
impl PyStratifiedKFold {
    #[new]
    #[pyo3(signature = (n_splits, shuffle=false, seed=42))]
    fn new(n_splits: usize, shuffle: bool, seed: u64) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::StratifiedKFold::new(n_splits)
                .map_err(to_py_err)?
                .with_shuffle(shuffle)
                .with_seed(seed),
        })
    }

    /// Returns `[(train_indices, test_indices), ...]`, one pair per fold,
    /// for integer class `targets`.
    fn split<'py>(&self, py: Python<'py>, targets: Vec<i64>) -> PyResult<Vec<FoldIndices<'py>>> {
        let folds = self.config.split(&targets).map_err(to_py_err)?;
        Ok(folds_to_py(py, folds))
    }
}

/// The group of every row, as integers or strings.
pub enum Groups {
    Integers(Vec<i64>),
    Strings(Vec<String>),
}

impl<'py> FromPyObject<'_, 'py> for Groups {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        // Arrays and similar containers are not Python sequences.
        let groups = if object.hasattr("tolist")? {
            object.call_method0("tolist")?
        } else {
            object.to_owned()
        };
        // A string is a sequence of strings, but never meant as groups.
        if !groups.is_instance_of::<PyString>() {
            if let Ok(groups) = groups.extract() {
                return Ok(Self::Integers(groups));
            }
            if let Ok(groups) = groups.extract() {
                return Ok(Self::Strings(groups));
            }
        }
        Err(PyTypeError::new_err(
            "groups must be a one-dimensional sequence of integers or strings",
        ))
    }
}

impl Groups {
    pub fn len(&self) -> usize {
        match self {
            Self::Integers(groups) => groups.len(),
            Self::Strings(groups) => groups.len(),
        }
    }
}

/// K-fold cross-validation index splitting that keeps the rows of each group
/// together, so a model is always tested on groups it has not seen.
#[pyclass(name = "GroupKFold")]
pub struct PyGroupKFold {
    config: machlearn::GroupKFold,
}

impl PyGroupKFold {
    pub fn folds(&self, groups: &Groups) -> PyResult<Vec<machlearn::Fold>> {
        match groups {
            Groups::Integers(groups) => self.config.split(groups),
            Groups::Strings(groups) => self.config.split(groups),
        }
        .map_err(to_py_err)
    }
}

#[pymethods]
impl PyGroupKFold {
    #[new]
    fn new(n_splits: usize) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::GroupKFold::new(n_splits).map_err(to_py_err)?,
        })
    }

    /// Returns `[(train_indices, test_indices), ...]`, one pair per fold,
    /// given the group of every row.
    fn split<'py>(&self, py: Python<'py>, groups: Groups) -> PyResult<Vec<FoldIndices<'py>>> {
        Ok(folds_to_py(py, self.folds(&groups)?))
    }
}

/// Cross-validation index splitting for rows sorted from oldest to newest.
///
/// Every fold trains only on rows before its test rows. `gap` rows are left
/// out in between, and `max_train_size` keeps only the most recent training
/// rows. By default the test size is the row count divided by `n_splits + 1`.
#[pyclass(name = "TimeSeriesSplit")]
pub struct PyTimeSeriesSplit {
    pub(crate) config: machlearn::TimeSeriesSplit,
}

#[pymethods]
impl PyTimeSeriesSplit {
    #[new]
    #[pyo3(signature = (n_splits, *, max_train_size=None, test_size=None, gap=0))]
    fn new(
        n_splits: usize,
        max_train_size: Option<usize>,
        test_size: Option<usize>,
        gap: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: machlearn::TimeSeriesSplit::new(n_splits)
                .map_err(to_py_err)?
                .with_max_train_size(max_train_size)
                .map_err(to_py_err)?
                .with_test_size(test_size)
                .map_err(to_py_err)?
                .with_gap(gap),
        })
    }

    /// Returns `[(train_indices, test_indices), ...]`, earliest fold first,
    /// for a dataset with `n_samples` rows.
    fn split<'py>(&self, py: Python<'py>, n_samples: usize) -> PyResult<Vec<FoldIndices<'py>>> {
        let folds = self.config.split(n_samples).map_err(to_py_err)?;
        Ok(folds_to_py(py, folds))
    }
}
