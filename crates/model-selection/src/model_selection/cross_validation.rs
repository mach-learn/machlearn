// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, ArrayView1, ArrayView2, Axis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::Fold;
use machlearn_core::core::{
    Dataset, Fit, FitWeighted, MlError, Predict, Result, validate_sample_weights,
};

/// Scores produced by evaluating an estimator across multiple folds.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrossValidationScores {
    scores: Vec<f64>,
}

impl CrossValidationScores {
    /// Returns scores in the same order as the supplied folds.
    #[must_use]
    pub fn scores(&self) -> &[f64] {
        &self.scores
    }

    /// Returns the arithmetic mean of all fold scores.
    #[must_use]
    pub fn mean(&self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let count = self.scores.len() as f64;
        self.scores.iter().map(|score| score / count).sum()
    }

    /// Returns the population standard deviation of the fold scores.
    #[must_use]
    pub fn standard_deviation(&self) -> f64 {
        let mean = self.mean();
        #[allow(clippy::cast_precision_loss)]
        let count = self.scores.len() as f64;
        let variance = self
            .scores
            .iter()
            .map(|score| (score - mean).powi(2))
            .sum::<f64>()
            / count;
        variance.sqrt()
    }
}

/// Fits and scores an estimator independently for every supplied fold.
///
/// Each fit receives a newly selected training [`Dataset`]. Predictions are
/// generated only for that fold's test features, preventing estimator or
/// preprocessing state from leaking between folds. Scores retain fold order.
///
/// # Errors
///
/// Returns an error when fewer than two folds are supplied, a fold is not a
/// complete and disjoint partition of the dataset, fitting or prediction
/// fails, the scorer fails, or a scorer returns NaN or infinity.
pub fn cross_validate<Target, Estimator, Model, Prediction, Scorer>(
    estimator: &Estimator,
    dataset: &Dataset<Target>,
    folds: &[Fold],
    scorer: Scorer,
) -> Result<CrossValidationScores>
where
    Target: Clone,
    for<'dataset> Estimator: Fit<&'dataset Dataset<Target>, (), Fitted = Model>,
    for<'features> Model: Predict<ArrayView2<'features, f64>, Output = Array1<Prediction>>,
    for<'actual, 'predicted> Scorer:
        Fn(ArrayView1<'actual, Target>, ArrayView1<'predicted, Prediction>) -> Result<f64>,
{
    score_folds(dataset.n_samples(), folds, |fold| {
        score_fold(estimator, dataset, fold, &scorer)
    })
}

/// Fits and scores an estimator across folds in parallel.
///
/// This is the parallel counterpart to [`cross_validate`]. Fold scores and
/// errors retain input-fold order regardless of execution order.
///
/// # Errors
///
/// Returns the same errors as [`cross_validate`].
#[cfg(feature = "parallel")]
pub fn cross_validate_parallel<Target, Estimator, Model, Prediction, Scorer>(
    estimator: &Estimator,
    dataset: &Dataset<Target>,
    folds: &[Fold],
    scorer: Scorer,
) -> Result<CrossValidationScores>
where
    Target: Clone + Sync,
    Estimator: Sync,
    Scorer: Sync,
    for<'dataset> Estimator: Fit<&'dataset Dataset<Target>, (), Fitted = Model>,
    for<'features> Model: Predict<ArrayView2<'features, f64>, Output = Array1<Prediction>>,
    for<'actual, 'predicted> Scorer:
        Fn(ArrayView1<'actual, Target>, ArrayView1<'predicted, Prediction>) -> Result<f64>,
{
    score_folds_parallel(dataset.n_samples(), folds, |fold| {
        score_fold(estimator, dataset, fold, &scorer)
    })
}

/// Fits and scores an estimator independently for every supplied fold, with
/// one sample weight per row of `dataset`.
///
/// Each fold fits with the weights of its training rows, and passes the
/// weights of its test rows to `scorer`. The weighted metrics fit that role
/// directly, such as `mean_squared_error_with_weights`; a scorer that should
/// treat test rows equally can ignore its last argument. The folds themselves
/// still count equally in [`CrossValidationScores::mean`].
///
/// # Errors
///
/// Returns the same errors as [`cross_validate`], and an error when the
/// weight count differs from the row count, a weight is negative or
/// non-finite, or the weights do not have a positive, finite sum. The
/// training rows of every fold must have a positive total weight, and so must
/// the test rows when the scorer uses weights.
pub fn cross_validate_with_weights<Target, Estimator, Model, Prediction, Scorer>(
    estimator: &Estimator,
    dataset: &Dataset<Target>,
    weights: ArrayView1<'_, f64>,
    folds: &[Fold],
    scorer: Scorer,
) -> Result<CrossValidationScores>
where
    Target: Clone,
    for<'dataset> Estimator: FitWeighted<&'dataset Dataset<Target>, (), Fitted = Model>,
    for<'features> Model: Predict<ArrayView2<'features, f64>, Output = Array1<Prediction>>,
    for<'actual, 'predicted, 'weights> Scorer: Fn(
        ArrayView1<'actual, Target>,
        ArrayView1<'predicted, Prediction>,
        ArrayView1<'weights, f64>,
    ) -> Result<f64>,
{
    validate_sample_weights(weights, dataset.n_samples())?;
    score_folds(dataset.n_samples(), folds, |fold| {
        score_fold_with_weights(estimator, dataset, weights, fold, &scorer)
    })
}

/// Fits and scores an estimator across folds in parallel, with one sample
/// weight per row of `dataset`.
///
/// This is the parallel counterpart to [`cross_validate_with_weights`]. Fold
/// scores and errors retain input-fold order regardless of execution order.
///
/// # Errors
///
/// Returns the same errors as [`cross_validate_with_weights`].
#[cfg(feature = "parallel")]
pub fn cross_validate_parallel_with_weights<Target, Estimator, Model, Prediction, Scorer>(
    estimator: &Estimator,
    dataset: &Dataset<Target>,
    weights: ArrayView1<'_, f64>,
    folds: &[Fold],
    scorer: Scorer,
) -> Result<CrossValidationScores>
where
    Target: Clone + Sync,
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
    validate_sample_weights(weights, dataset.n_samples())?;
    score_folds_parallel(dataset.n_samples(), folds, |fold| {
        score_fold_with_weights(estimator, dataset, weights, fold, &scorer)
    })
}

fn score_folds(
    n_samples: usize,
    folds: &[Fold],
    score_fold: impl Fn(&Fold) -> Result<f64>,
) -> Result<CrossValidationScores> {
    validate_folds(folds, n_samples)?;
    let scores = folds
        .iter()
        .enumerate()
        .map(|(fold_index, fold)| finite_score(score_fold(fold)?, fold_index))
        .collect::<Result<Vec<_>>>()?;
    Ok(CrossValidationScores { scores })
}

#[cfg(feature = "parallel")]
fn score_folds_parallel(
    n_samples: usize,
    folds: &[Fold],
    score_fold: impl Fn(&Fold) -> Result<f64> + Sync,
) -> Result<CrossValidationScores> {
    validate_folds(folds, n_samples)?;
    // Collecting before looking for errors keeps the first fold's error.
    let results: Vec<_> = folds
        .par_iter()
        .enumerate()
        .map(|(fold_index, fold)| finite_score(score_fold(fold)?, fold_index))
        .collect();
    let scores = results.into_iter().collect::<Result<Vec<_>>>()?;
    Ok(CrossValidationScores { scores })
}

fn finite_score(score: f64, fold_index: usize) -> Result<f64> {
    if !score.is_finite() {
        return Err(MlError::NonFiniteCrossValidationScore { fold_index });
    }
    Ok(score)
}

pub(super) fn validate_folds(folds: &[Fold], n_samples: usize) -> Result<()> {
    if folds.len() < 2 {
        return Err(MlError::InvalidFoldCount {
            n_splits: folds.len(),
        });
    }
    for (fold_index, fold) in folds.iter().enumerate() {
        validate_fold(fold, fold_index, n_samples)?;
    }
    Ok(())
}

fn validate_fold(fold: &Fold, fold_index: usize, n_samples: usize) -> Result<()> {
    if fold.train_indices().is_empty()
        || fold.test_indices().is_empty()
        || fold.train_size() + fold.test_size() + fold.unused_indices().len() != n_samples
    {
        return Err(MlError::InvalidFoldPartition { fold_index });
    }

    let mut observed = vec![false; n_samples];
    let indices = fold
        .train_indices()
        .iter()
        .chain(fold.test_indices())
        .chain(fold.unused_indices());
    for &sample_index in indices {
        let Some(was_observed) = observed.get_mut(sample_index) else {
            return Err(MlError::InvalidFoldPartition { fold_index });
        };
        if *was_observed {
            return Err(MlError::InvalidFoldPartition { fold_index });
        }
        *was_observed = true;
    }
    Ok(())
}

fn score_fold<Target, Estimator, Model, Prediction, Scorer>(
    estimator: &Estimator,
    dataset: &Dataset<Target>,
    fold: &Fold,
    scorer: &Scorer,
) -> Result<f64>
where
    Target: Clone,
    for<'dataset> Estimator: Fit<&'dataset Dataset<Target>, (), Fitted = Model>,
    for<'features> Model: Predict<ArrayView2<'features, f64>, Output = Array1<Prediction>>,
    for<'actual, 'predicted> Scorer:
        Fn(ArrayView1<'actual, Target>, ArrayView1<'predicted, Prediction>) -> Result<f64>,
{
    let training = select(dataset, fold.train_indices())?;
    let testing = select(dataset, fold.test_indices())?;
    let model = estimator.fit(&training, ())?;
    let predictions = model.predict(testing.records())?;
    scorer(testing.targets(), predictions.view())
}

fn score_fold_with_weights<Target, Estimator, Model, Prediction, Scorer>(
    estimator: &Estimator,
    dataset: &Dataset<Target>,
    weights: ArrayView1<'_, f64>,
    fold: &Fold,
    scorer: &Scorer,
) -> Result<f64>
where
    Target: Clone,
    for<'dataset> Estimator: FitWeighted<&'dataset Dataset<Target>, (), Fitted = Model>,
    for<'features> Model: Predict<ArrayView2<'features, f64>, Output = Array1<Prediction>>,
    for<'actual, 'predicted, 'weights> Scorer: Fn(
        ArrayView1<'actual, Target>,
        ArrayView1<'predicted, Prediction>,
        ArrayView1<'weights, f64>,
    ) -> Result<f64>,
{
    let training = select(dataset, fold.train_indices())?;
    let training_weights = weights.select(Axis(0), fold.train_indices());
    let testing = select(dataset, fold.test_indices())?;
    let testing_weights = weights.select(Axis(0), fold.test_indices());
    let model = estimator.fit_weighted(&training, (), training_weights.view())?;
    let predictions = model.predict(testing.records())?;
    scorer(
        testing.targets(),
        predictions.view(),
        testing_weights.view(),
    )
}

pub(super) fn select<Target: Clone>(
    dataset: &Dataset<Target>,
    indices: &[usize],
) -> Result<Dataset<Target>> {
    let records = dataset.records().select(Axis(0), indices);
    let targets = dataset.targets().select(Axis(0), indices);
    Dataset::new(records, targets)
}
