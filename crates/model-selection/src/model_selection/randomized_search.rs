// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, ArrayView1, ArrayView2};

use super::{
    Fold, GridSearchResult, ParameterGrid, ParameterSet, ScoreDirection,
    cross_validation::{cross_validate, cross_validate_with_weights, validate_folds},
    grid_search::evaluate_candidates,
};
#[cfg(feature = "parallel")]
use super::{
    cross_validation::{cross_validate_parallel, cross_validate_parallel_with_weights},
    grid_search::evaluate_candidates_parallel,
};
use machlearn_core::core::{Dataset, Fit, FitWeighted, Predict, Result};

/// Evaluates and ranks `n_iter` randomly drawn assignments from a
/// hyperparameter grid.
///
/// Unlike [`super::grid_search`], which exhaustively evaluates every
/// combination, this draws `n_iter` assignments via
/// [`ParameterGrid::sample_combinations`], choosing each parameter's value
/// independently and uniformly from its candidates on every draw. This
/// trades an exhaustive search for a bounded evaluation budget, letting a
/// grid with far too many combinations to enumerate still be searched.
/// `estimator_factory` builds a configured estimator from each drawn
/// parameter set; every estimator is then fitted independently for every
/// fold through the same isolation guarantees as [`super::cross_validate`].
/// Results are ranked by mean score.
///
/// # Errors
///
/// Returns an error when `n_iter` is zero, folds are invalid, fitting or
/// prediction fails, or the scorer fails or returns a non-finite value.
#[allow(clippy::too_many_arguments)]
pub fn randomized_search<Target, Factory, Estimator, Model, Prediction, Scorer>(
    grid: &ParameterGrid,
    n_iter: usize,
    seed: u64,
    estimator_factory: Factory,
    dataset: &Dataset<Target>,
    folds: &[Fold],
    scorer: Scorer,
    direction: ScoreDirection,
) -> Result<GridSearchResult>
where
    Target: Clone,
    Factory: Fn(&ParameterSet) -> Result<Estimator>,
    for<'dataset> Estimator: Fit<&'dataset Dataset<Target>, (), Fitted = Model>,
    for<'features> Model: Predict<ArrayView2<'features, f64>, Output = Array1<Prediction>>,
    for<'actual, 'predicted> Scorer:
        Fn(ArrayView1<'actual, Target>, ArrayView1<'predicted, Prediction>) -> Result<f64>,
{
    validate_folds(folds, dataset.n_samples())?;
    evaluate_candidates(
        grid.sample_combinations(n_iter, seed)?,
        direction,
        |parameters| cross_validate(&estimator_factory(parameters)?, dataset, folds, &scorer),
    )
}

/// Evaluates and ranks randomly drawn assignments, with
/// one sample weight per row of `dataset`.
///
/// This works like [`randomized_search`], but fits and scores every fold with weights
/// as [`super::cross_validate_with_weights`] does.
///
/// # Errors
///
/// Returns the same errors as [`randomized_search`], and an error when the weight
/// count differs from the row count, a weight is negative or non-finite, or
/// the weights do not have a positive, finite sum, in total or within the
/// training rows of a fold.
#[allow(clippy::too_many_arguments)]
pub fn randomized_search_with_weights<Target, Factory, Estimator, Model, Prediction, Scorer>(
    grid: &ParameterGrid,
    n_iter: usize,
    seed: u64,
    estimator_factory: Factory,
    dataset: &Dataset<Target>,
    weights: ArrayView1<'_, f64>,
    folds: &[Fold],
    scorer: Scorer,
    direction: ScoreDirection,
) -> Result<GridSearchResult>
where
    Target: Clone,
    Factory: Fn(&ParameterSet) -> Result<Estimator>,
    for<'dataset> Estimator: FitWeighted<&'dataset Dataset<Target>, (), Fitted = Model>,
    for<'features> Model: Predict<ArrayView2<'features, f64>, Output = Array1<Prediction>>,
    for<'actual, 'predicted, 'weights> Scorer: Fn(
        ArrayView1<'actual, Target>,
        ArrayView1<'predicted, Prediction>,
        ArrayView1<'weights, f64>,
    ) -> Result<f64>,
{
    validate_folds(folds, dataset.n_samples())?;
    evaluate_candidates(
        grid.sample_combinations(n_iter, seed)?,
        direction,
        |parameters| {
            cross_validate_with_weights(
                &estimator_factory(parameters)?,
                dataset,
                weights,
                folds,
                &scorer,
            )
        },
    )
}

/// Evaluates randomly drawn parameter assignments and their folds in
/// parallel.
///
/// This is the parallel counterpart to [`randomized_search`]. Ranked
/// entries, fold scores, tie-breaking, and errors retain deterministic
/// draw and fold order.
///
/// # Errors
///
/// Returns the same errors as [`randomized_search`].
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
pub fn randomized_search_parallel<Target, Factory, Estimator, Model, Prediction, Scorer>(
    grid: &ParameterGrid,
    n_iter: usize,
    seed: u64,
    estimator_factory: Factory,
    dataset: &Dataset<Target>,
    folds: &[Fold],
    scorer: Scorer,
    direction: ScoreDirection,
) -> Result<GridSearchResult>
where
    Target: Clone + Sync,
    Factory: Fn(&ParameterSet) -> Result<Estimator> + Sync,
    Estimator: Sync,
    Scorer: Sync,
    for<'dataset> Estimator: Fit<&'dataset Dataset<Target>, (), Fitted = Model>,
    for<'features> Model: Predict<ArrayView2<'features, f64>, Output = Array1<Prediction>>,
    for<'actual, 'predicted> Scorer:
        Fn(ArrayView1<'actual, Target>, ArrayView1<'predicted, Prediction>) -> Result<f64>,
{
    validate_folds(folds, dataset.n_samples())?;
    evaluate_candidates_parallel(
        grid.sample_combinations(n_iter, seed)?,
        direction,
        |parameters| {
            cross_validate_parallel(&estimator_factory(parameters)?, dataset, folds, &scorer)
        },
    )
}

/// Evaluates parameter assignments and their folds in parallel, with one
/// sample weight per row of `dataset`.
///
/// This is the parallel counterpart to [`randomized_search_with_weights`]. Ranked
/// entries, fold scores, tie-breaking, and errors retain deterministic order.
///
/// # Errors
///
/// Returns the same errors as [`randomized_search_with_weights`].
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
pub fn randomized_search_parallel_with_weights<
    Target,
    Factory,
    Estimator,
    Model,
    Prediction,
    Scorer,
>(
    grid: &ParameterGrid,
    n_iter: usize,
    seed: u64,
    estimator_factory: Factory,
    dataset: &Dataset<Target>,
    weights: ArrayView1<'_, f64>,
    folds: &[Fold],
    scorer: Scorer,
    direction: ScoreDirection,
) -> Result<GridSearchResult>
where
    Target: Clone + Sync,
    Factory: Fn(&ParameterSet) -> Result<Estimator> + Sync,
    Estimator: Sync,
    Scorer: Sync,
    for<'dataset> Estimator: FitWeighted<&'dataset Dataset<Target>, (), Fitted = Model>,
    for<'features> Model: Predict<ArrayView2<'features, f64>, Output = Array1<Prediction>>,
    for<'actual, 'predicted, 'weights> Scorer: Fn(
        ArrayView1<'actual, Target>,
        ArrayView1<'predicted, Prediction>,
        ArrayView1<'weights, f64>,
    ) -> Result<f64>,
{
    validate_folds(folds, dataset.n_samples())?;
    evaluate_candidates_parallel(
        grid.sample_combinations(n_iter, seed)?,
        direction,
        |parameters| {
            cross_validate_parallel_with_weights(
                &estimator_factory(parameters)?,
                dataset,
                weights,
                folds,
                &scorer,
            )
        },
    )
}
