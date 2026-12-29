//! Cross-validation, hyperparameter search, score curves, and permutation
//! importance for any Python estimator.

use machlearn::{
    Dataset, DatasetWithMissing, ParameterGrid, ParameterSet, ParameterValue, Samples,
    ScoreDirection,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use crate::callback::{Estimator, Exceptions, Model, Response, Scorer, Target, Targets};
use crate::error::to_py_err;
use crate::model_selection::{Groups, PyGroupKFold, PyKFold, PyStratifiedKFold, PyTimeSeriesSplit};

/// The fold splitters accepted as a `cv` argument.
#[derive(FromPyObject)]
pub enum Splitter<'py> {
    KFold(PyRef<'py, PyKFold>),
    StratifiedKFold(PyRef<'py, PyStratifiedKFold>),
    GroupKFold(PyRef<'py, PyGroupKFold>),
    TimeSeriesSplit(PyRef<'py, PyTimeSeriesSplit>),
}

impl Splitter<'_> {
    fn split<Data: Samples<Target: Target>>(
        &self,
        dataset: &Data,
        groups: Option<&Groups>,
    ) -> PyResult<Vec<machlearn::Fold>> {
        if groups.is_some() && !matches!(self, Self::GroupKFold(_)) {
            return Err(PyValueError::new_err(
                "groups can only be used with GroupKFold; other splitters would ignore them",
            ));
        }
        match self {
            Self::KFold(splitter) => splitter
                .config
                .split(dataset.n_samples())
                .map_err(to_py_err),
            Self::StratifiedKFold(splitter) => {
                Data::Target::stratify(splitter.config, &dataset.targets().to_vec())
            }
            Self::GroupKFold(splitter) => {
                let groups = groups
                    .ok_or_else(|| PyValueError::new_err("GroupKFold needs the groups argument"))?;
                if groups.len() != dataset.n_samples() {
                    return Err(PyValueError::new_err(format!(
                        "received {} rows but {} groups",
                        dataset.n_samples(),
                        groups.len()
                    )));
                }
                splitter.folds(groups)
            }
            Self::TimeSeriesSplit(splitter) => splitter
                .config
                .split(dataset.n_samples())
                .map_err(to_py_err),
        }
    }
}

/// Runs a generic function with a dataset of whichever target type was given.
/// Records with `NaN` make a `DatasetWithMissing`.
macro_rules! with_dataset {
    ($records:expr, $targets:expr, $response:expr, |$dataset:ident| $body:expr) => {{
        let records = $records.as_array().to_owned();
        let missing = records.iter().any(|value| value.is_nan());
        match $targets {
            Targets::Continuous(targets) => {
                if matches!($response, Response::Probabilities) {
                    return Err(PyValueError::new_err(
                        "probabilities=True needs integer class targets",
                    ));
                }
                with_dataset!(@build missing, records, targets, |$dataset| $body)
            }
            Targets::Classes(targets) => {
                with_dataset!(@build missing, records, targets, |$dataset| $body)
            }
        }
    }};
    (@build $missing:ident, $records:ident, $targets:ident, |$dataset:ident| $body:expr) => {
        if $missing {
            let $dataset = DatasetWithMissing::new($records, $targets).map_err(to_py_err)?;
            $body
        } else {
            let $dataset = Dataset::new($records, $targets).map_err(to_py_err)?;
            $body
        }
    };
}

const fn response(probabilities: bool) -> Response {
    if probabilities {
        Response::Probabilities
    } else {
        Response::Predictions
    }
}

const fn direction(maximize: bool) -> ScoreDirection {
    if maximize {
        ScoreDirection::Maximize
    } else {
        ScoreDirection::Minimize
    }
}

/// Fits and scores a new estimator on every fold, and returns one score per
/// fold.
///
/// `estimator_factory` is called without arguments to make each estimator, so
/// a class such as `LinearRegression` works as it is. Integer `targets` train
/// classifiers with `fit(records, targets)`; float `targets` train regressors
/// with `fit(Dataset(records, targets))`.
///
/// `records` may hold missing values (`NaN`). Regressors are then trained with
/// `fit(records, targets)`, because a `Dataset` cannot hold them, so the
/// estimator must accept that: `HistGradientBoostingRegressor` does, and so
/// does a `Pipeline` that starts with a `SimpleImputer`.
///
/// With `sample_weight`, each fold trains with its rows' weights, and
/// `scorer` receives its test rows' weights as `sample_weight`.
///
/// `scorer` is called with `(actual, predicted)`. With `probabilities=True`
/// it is called with `(actual, probabilities, classes)` instead, using the
/// estimator's `predict_proba` and `classes`. `multiclass_log_loss` and
/// `roc_auc_score_ovr` take those arguments, for two or more classes.
///
/// `groups` holds the group of every row, and is needed by `GroupKFold` only.
#[pyfunction]
#[pyo3(signature = (
    estimator_factory, records, targets, cv, scorer, sample_weight=None, *,
    probabilities=false, groups=None
))]
#[allow(clippy::too_many_arguments)]
pub fn cross_validate<'py>(
    estimator_factory: &Bound<'py, PyAny>,
    records: PyReadonlyArray2<'py, f64>,
    targets: Targets,
    cv: Splitter<'py>,
    scorer: &Bound<'py, PyAny>,
    sample_weight: Option<PyReadonlyArray1<'py, f64>>,
    probabilities: bool,
    groups: Option<Groups>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let response = response(probabilities);
    let exceptions = Exceptions::default();
    let estimator = Estimator {
        factory: estimator_factory,
        parameters: None,
        response,
        exceptions: &exceptions,
    };
    let scorer = Scorer {
        function: scorer,
        exceptions: &exceptions,
    };
    let result = with_dataset!(records, targets, response, |dataset| {
        let folds = cv.split(&dataset, groups.as_ref())?;
        match &sample_weight {
            Some(weights) => machlearn::cross_validate_with_weights(
                &estimator,
                &dataset,
                weights.as_array(),
                &folds,
                |actual, predicted, weights| scorer.score(actual, predicted, Some(weights)),
            ),
            None => machlearn::cross_validate(&estimator, &dataset, &folds, |actual, predicted| {
                scorer.score(actual, predicted, None)
            }),
        }
    });
    let scores = exceptions.finish(result)?;
    Ok(scores.scores().to_pyarray(estimator_factory.py()))
}

/// Candidate values for every searched parameter.
///
/// The Rust grid only holds each value's position. The values themselves stay
/// Python objects, so any type works, including `None`.
struct Candidates<'py> {
    values: Vec<(String, Vec<Bound<'py, PyAny>>)>,
    grid: ParameterGrid,
}

impl<'py> Candidates<'py> {
    fn new(param_grid: &Bound<'py, PyDict>) -> PyResult<Self> {
        let mut values = Vec::with_capacity(param_grid.len());
        let mut grid = ParameterGrid::new();
        for (name, candidates) in param_grid {
            let name: String = name.extract()?;
            if candidates.is_instance_of::<PyString>() {
                return Err(PyTypeError::new_err(format!(
                    "param_grid[{name:?}] must be a list of values, not a string"
                )));
            }
            let candidates = candidates.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            grid.insert_parameter(name.as_str(), 0..candidates.len())
                .map_err(to_py_err)?;
            values.push((name, candidates));
        }
        Ok(Self { values, grid })
    }

    /// Looks up the Python values that a grid combination stands for.
    fn parameters(&self, py: Python<'py>, set: &ParameterSet) -> PyResult<Bound<'py, PyDict>> {
        let parameters = PyDict::new(py);
        for (name, values) in &self.values {
            let index = set.get(name).and_then(ParameterValue::as_u64);
            let value = index.and_then(|index| values.get(usize::try_from(index).ok()?));
            parameters.set_item(name, value)?;
        }
        Ok(parameters)
    }
}

/// One evaluated parameter combination.
#[pyclass(name = "GridSearchEntry", frozen)]
pub struct PyGridSearchEntry {
    /// The parameters passed to the estimator factory.
    #[pyo3(get)]
    params: Py<PyDict>,
    /// One score per fold.
    #[pyo3(get)]
    scores: Py<PyArray1<f64>>,
    /// The mean of `scores`.
    #[pyo3(get)]
    mean_score: f64,
    /// The position in the ranking, starting at 1.
    #[pyo3(get)]
    rank: usize,
}

/// Every evaluated parameter combination, best first.
#[pyclass(name = "GridSearchResult", frozen)]
pub struct PyGridSearchResult {
    entries: Vec<Py<PyGridSearchEntry>>,
}

#[pymethods]
impl PyGridSearchResult {
    /// Returns all combinations, best first.
    #[getter]
    fn entries(&self, py: Python<'_>) -> Vec<Py<PyGridSearchEntry>> {
        self.entries
            .iter()
            .map(|entry| entry.clone_ref(py))
            .collect()
    }

    /// Returns the best combination.
    #[getter]
    fn best(&self, py: Python<'_>) -> Option<Py<PyGridSearchEntry>> {
        self.entries.first().map(|entry| entry.clone_ref(py))
    }

    fn __len__(&self) -> usize {
        self.entries.len()
    }
}

/// How many grid combinations to evaluate.
#[derive(Clone, Copy)]
enum Search {
    All,
    Sampled { n_iter: usize, seed: u64 },
}

struct SearchArguments<'a, 'py> {
    estimator_factory: &'a Bound<'py, PyAny>,
    param_grid: &'a Bound<'py, PyDict>,
    records: PyReadonlyArray2<'py, f64>,
    targets: Targets,
    cv: Splitter<'py>,
    scorer: &'a Bound<'py, PyAny>,
    maximize: bool,
    sample_weight: Option<PyReadonlyArray1<'py, f64>>,
    probabilities: bool,
    groups: Option<Groups>,
}

fn search(kind: Search, arguments: SearchArguments<'_, '_>) -> PyResult<PyGridSearchResult> {
    let py = arguments.estimator_factory.py();
    let candidates = Candidates::new(arguments.param_grid)?;
    let grid = &candidates.grid;
    let direction = direction(arguments.maximize);
    let response = response(arguments.probabilities);
    let exceptions = Exceptions::default();
    let factory = |set: &ParameterSet| {
        Ok(Estimator {
            factory: arguments.estimator_factory,
            parameters: Some(exceptions.record(candidates.parameters(py, set))?),
            response,
            exceptions: &exceptions,
        })
    };
    let scorer = Scorer {
        function: arguments.scorer,
        exceptions: &exceptions,
    };

    let result = with_dataset!(arguments.records, arguments.targets, response, |dataset| {
        let folds = arguments.cv.split(&dataset, arguments.groups.as_ref())?;
        if let Some(weights) = &arguments.sample_weight {
            let weights = weights.as_array();
            let score = |actual: ndarray::ArrayView1<'_, _>,
                         predicted: ndarray::ArrayView1<'_, _>,
                         weights: ndarray::ArrayView1<'_, f64>| {
                scorer.score(actual, predicted, Some(weights))
            };
            match kind {
                Search::All => machlearn::grid_search_with_weights(
                    grid, factory, &dataset, weights, &folds, score, direction,
                ),
                Search::Sampled { n_iter, seed } => machlearn::randomized_search_with_weights(
                    grid, n_iter, seed, factory, &dataset, weights, &folds, score, direction,
                ),
            }
        } else {
            let score = |actual: ndarray::ArrayView1<'_, _>,
                         predicted: ndarray::ArrayView1<'_, _>| {
                scorer.score(actual, predicted, None)
            };
            match kind {
                Search::All => {
                    machlearn::grid_search(grid, factory, &dataset, &folds, score, direction)
                }
                Search::Sampled { n_iter, seed } => machlearn::randomized_search(
                    grid, n_iter, seed, factory, &dataset, &folds, score, direction,
                ),
            }
        }
    });
    let result = exceptions.finish(result)?;

    let entries = result
        .entries()
        .iter()
        .map(|entry| {
            Py::new(
                py,
                PyGridSearchEntry {
                    params: candidates.parameters(py, entry.parameters())?.unbind(),
                    scores: entry.scores().scores().to_pyarray(py).unbind(),
                    mean_score: entry.mean_score(),
                    rank: entry.rank(),
                },
            )
        })
        .collect::<PyResult<_>>()?;
    Ok(PyGridSearchResult { entries })
}

/// Cross-validates every combination of the values in `param_grid`.
///
/// `estimator_factory` is called with one keyword argument per parameter, so
/// `grid_search(RidgeRegression, {"alpha": [0.1, 1.0]}, ...)` works directly.
/// Set `maximize` to `False` for a scorer where lower is better, such as an
/// error or a loss. The other arguments are as for `cross_validate`.
#[pyfunction]
#[pyo3(signature = (
    estimator_factory, param_grid, records, targets, cv, scorer, *, maximize, sample_weight=None,
    probabilities=false, groups=None
))]
#[allow(clippy::too_many_arguments)]
pub fn grid_search<'py>(
    estimator_factory: &Bound<'py, PyAny>,
    param_grid: &Bound<'py, PyDict>,
    records: PyReadonlyArray2<'py, f64>,
    targets: Targets,
    cv: Splitter<'py>,
    scorer: &Bound<'py, PyAny>,
    maximize: bool,
    sample_weight: Option<PyReadonlyArray1<'py, f64>>,
    probabilities: bool,
    groups: Option<Groups>,
) -> PyResult<PyGridSearchResult> {
    search(
        Search::All,
        SearchArguments {
            estimator_factory,
            param_grid,
            records,
            targets,
            cv,
            scorer,
            maximize,
            sample_weight,
            probabilities,
            groups,
        },
    )
}

/// Cross-validates `n_iter` randomly chosen combinations from `param_grid`,
/// without repeating any. The other arguments are as for `grid_search`.
#[pyfunction]
#[pyo3(signature = (
    estimator_factory, param_grid, records, targets, cv, scorer, *, n_iter, maximize, seed=42,
    sample_weight=None, probabilities=false, groups=None
))]
#[allow(clippy::too_many_arguments)]
pub fn randomized_search<'py>(
    estimator_factory: &Bound<'py, PyAny>,
    param_grid: &Bound<'py, PyDict>,
    records: PyReadonlyArray2<'py, f64>,
    targets: Targets,
    cv: Splitter<'py>,
    scorer: &Bound<'py, PyAny>,
    n_iter: usize,
    maximize: bool,
    seed: u64,
    sample_weight: Option<PyReadonlyArray1<'py, f64>>,
    probabilities: bool,
    groups: Option<Groups>,
) -> PyResult<PyGridSearchResult> {
    search(
        Search::Sampled { n_iter, seed },
        SearchArguments {
            estimator_factory,
            param_grid,
            records,
            targets,
            cv,
            scorer,
            maximize,
            sample_weight,
            probabilities,
            groups,
        },
    )
}

/// Train and test scores, each shaped `(n_points, n_folds)`.
type Curve<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);

fn curve_to_py<'py>(py: Python<'py>, curve: &machlearn::CurveScores) -> Curve<'py> {
    (
        curve.train_scores().to_pyarray(py),
        curve.test_scores().to_pyarray(py),
    )
}

/// Scores an estimator trained on growing numbers of rows.
///
/// Returns `(train_scores, test_scores)`, each with one row per entry of
/// `train_sizes` and one column per fold. The other arguments are as for
/// `cross_validate`.
#[pyfunction]
#[pyo3(signature = (
    estimator_factory, train_sizes, records, targets, cv, scorer, *,
    probabilities=false, groups=None
))]
#[allow(clippy::too_many_arguments)]
pub fn learning_curve<'py>(
    estimator_factory: &Bound<'py, PyAny>,
    train_sizes: Vec<usize>,
    records: PyReadonlyArray2<'py, f64>,
    targets: Targets,
    cv: Splitter<'py>,
    scorer: &Bound<'py, PyAny>,
    probabilities: bool,
    groups: Option<Groups>,
) -> PyResult<Curve<'py>> {
    let response = response(probabilities);
    let exceptions = Exceptions::default();
    let estimator = Estimator {
        factory: estimator_factory,
        parameters: None,
        response,
        exceptions: &exceptions,
    };
    let scorer = Scorer {
        function: scorer,
        exceptions: &exceptions,
    };
    let result = with_dataset!(records, targets, response, |dataset| {
        let folds = cv.split(&dataset, groups.as_ref())?;
        machlearn::learning_curve(
            &estimator,
            &train_sizes,
            &dataset,
            &folds,
            |actual, predicted| scorer.score(actual, predicted, None),
        )
    });
    Ok(curve_to_py(
        estimator_factory.py(),
        &exceptions.finish(result)?,
    ))
}

/// Scores an estimator for each value of one parameter.
///
/// `estimator_factory` is called with `param_name` as a keyword argument.
/// Returns `(train_scores, test_scores)`, each with one row per entry of
/// `param_range` and one column per fold. The other arguments are as for
/// `cross_validate`.
#[pyfunction]
#[pyo3(signature = (
    estimator_factory, param_name, param_range, records, targets, cv, scorer, *,
    probabilities=false, groups=None
))]
#[allow(clippy::too_many_arguments)]
pub fn validation_curve<'py>(
    estimator_factory: &Bound<'py, PyAny>,
    param_name: &str,
    param_range: &Bound<'py, PyAny>,
    records: PyReadonlyArray2<'py, f64>,
    targets: Targets,
    cv: Splitter<'py>,
    scorer: &Bound<'py, PyAny>,
    probabilities: bool,
    groups: Option<Groups>,
) -> PyResult<Curve<'py>> {
    let py = estimator_factory.py();
    let values = param_range.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let response = response(probabilities);
    let exceptions = Exceptions::default();
    let factory = |value: &Bound<'py, PyAny>| {
        let parameters = PyDict::new(py);
        exceptions.record(parameters.set_item(param_name, value))?;
        Ok(Estimator {
            factory: estimator_factory,
            parameters: Some(parameters),
            response,
            exceptions: &exceptions,
        })
    };
    let scorer = Scorer {
        function: scorer,
        exceptions: &exceptions,
    };
    let result = with_dataset!(records, targets, response, |dataset| {
        let folds = cv.split(&dataset, groups.as_ref())?;
        machlearn::validation_curve(&values, factory, &dataset, &folds, |actual, predicted| {
            scorer.score(actual, predicted, None)
        })
    });
    Ok(curve_to_py(py, &exceptions.finish(result)?))
}

/// How much a model's score gets worse when each feature is shuffled.
#[pyclass(name = "PermutationImportance", frozen)]
pub struct PyPermutationImportance {
    inner: machlearn::PermutationImportance,
}

#[pymethods]
impl PyPermutationImportance {
    /// Returns every measurement, shaped `(n_features, n_repeats)`.
    #[getter]
    fn importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.importances().to_pyarray(py)
    }

    /// Returns the mean importance of every feature.
    #[getter]
    fn importances_mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.importances_mean().into_pyarray(py)
    }

    /// Returns the standard deviation of every feature's importance.
    #[getter]
    fn importances_std<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.importances_std().into_pyarray(py)
    }
}

/// Measures how much a trained `model` relies on each feature.
///
/// Each feature is shuffled `n_repeats` times. A larger importance means the
/// score got worse by more. Set `maximize` to `False` for a scorer where
/// lower is better. `probabilities` is as for `cross_validate`.
#[pyfunction]
#[pyo3(signature = (
    model, records, targets, scorer, *, maximize, n_repeats=5, seed=42, probabilities=false
))]
#[allow(clippy::too_many_arguments)]
pub fn permutation_importance<'py>(
    model: &Bound<'py, PyAny>,
    records: PyReadonlyArray2<'py, f64>,
    targets: Targets,
    scorer: &Bound<'py, PyAny>,
    maximize: bool,
    n_repeats: usize,
    seed: u64,
    probabilities: bool,
) -> PyResult<PyPermutationImportance> {
    let response = response(probabilities);
    let exceptions = Exceptions::default();
    let scorer = Scorer {
        function: scorer,
        exceptions: &exceptions,
    };
    let result = with_dataset!(records, targets, response, |dataset| {
        machlearn::permutation_importance(
            &Model::trained_on(&dataset, model.clone(), response, &exceptions),
            &dataset,
            |actual, predicted| scorer.score(actual, predicted, None),
            direction(maximize),
            n_repeats,
            seed,
        )
    });
    Ok(PyPermutationImportance {
        inner: exceptions.finish(result)?,
    })
}
