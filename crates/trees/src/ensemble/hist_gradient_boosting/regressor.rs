// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use std::borrow::Cow;

use ndarray::{Array1, ArrayView1, ArrayView2, Axis};

use super::{
    boosting::{Ensemble, Objective, ensemble_accessors},
    settings::{EarlyStopping, Settings, shared_options},
};
use machlearn_core::core::{
    Fit, FitWeighted, MlError, Predict, Result, Samples, validate_features_allow_nan,
    validate_sample_weights,
};

/// Configures histogram-based gradient-boosted regression.
///
/// Every feature is binned once, into at most `max_bins` bins. Each iteration
/// then grows one tree on the residuals, always splitting the leaf that lowers
/// the squared error the most, which is much faster than
/// [`crate::ensemble::GradientBoostingRegressor`] on large data.
///
/// `NaN` marks a missing value. Every split learns which side missing values
/// go to; if a split saw none in training, they follow the larger child. Use
/// [`Self::fit_with_missing`] to train on them, or [`Self::fit`] with a
/// [`DatasetWithMissing`](machlearn_core::core::DatasetWithMissing), since
/// [`Dataset`](machlearn_core::core::Dataset) rejects `NaN`.
///
/// ```
/// use machlearn_trees::ensemble::HistGradientBoostingRegressor;
/// use ndarray::array;
///
/// let records = array![[1.0], [2.0], [f64::NAN], [8.0], [9.0], [f64::NAN]];
/// let targets = array![1.0, 1.0, 5.0, 9.0, 9.0, 5.0];
/// let model = HistGradientBoostingRegressor::new()
///     .with_min_samples_leaf(1)?
///     .fit_with_missing(records.view(), targets.view())?;
/// let predictions = model.predict(array![[f64::NAN]].view())?;
/// assert!((predictions[0] - 5.0).abs() < 0.01);
/// # Ok::<(), machlearn_core::core::MlError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HistGradientBoostingRegressor {
    settings: Settings,
}

shared_options!(HistGradientBoostingRegressor);

impl Default for HistGradientBoostingRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl HistGradientBoostingRegressor {
    /// Creates a regressor with up to 100 trees of 31 leaves, a learning rate
    /// of `0.1`, and no early stopping.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            settings: Settings::DEFAULT,
        }
    }

    /// Fits a [`Dataset`](machlearn_core::core::Dataset), or a
    /// [`DatasetWithMissing`](machlearn_core::core::DatasetWithMissing).
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::fit_with_missing`].
    pub fn fit<Data: Samples<Target = f64>>(
        &self,
        dataset: &Data,
    ) -> Result<FittedHistGradientBoostingRegressor> {
        self.fit_with_missing(dataset.records(), dataset.targets())
    }

    /// Fits like [`Self::fit`], but lets each row count according to its entry
    /// in `weights`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::fit_with_missing_weighted`].
    pub fn fit_weighted<Data: Samples<Target = f64>>(
        &self,
        dataset: &Data,
        weights: ArrayView1<'_, f64>,
    ) -> Result<FittedHistGradientBoostingRegressor> {
        self.fit_with_missing_weighted(dataset.records(), dataset.targets(), weights)
    }

    /// Fits `records`, in which `NaN` marks a missing value.
    ///
    /// # Errors
    ///
    /// Returns an error when the records are empty or contain an infinity, the
    /// target count differs from the row count, a target is not finite, or
    /// there are too few rows to hold any out for early stopping.
    pub fn fit_with_missing(
        &self,
        records: ArrayView2<'_, f64>,
        targets: ArrayView1<'_, f64>,
    ) -> Result<FittedHistGradientBoostingRegressor> {
        self.fit_with_missing_weighted(records, targets, Array1::ones(records.nrows()).view())
    }

    /// Fits like [`Self::fit_with_missing`], but lets each row count according
    /// to its entry in `weights`.
    ///
    /// Only relative weights matter. Feature bins and `min_samples_leaf` count
    /// rows, not weight. Rows with a weight of zero are ignored.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::fit_with_missing`], and an error when the
    /// weights do not match the rows or are not usable.
    pub fn fit_with_missing_weighted(
        &self,
        records: ArrayView2<'_, f64>,
        targets: ArrayView1<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<FittedHistGradientBoostingRegressor> {
        let rows = TrainingRows::new(records, targets, weights)?;
        if let Some((index, _)) = rows
            .targets
            .iter()
            .enumerate()
            .find(|(_, target)| !target.is_finite())
        {
            return Err(MlError::NonFiniteActualTarget { index });
        }
        let objective = Objective::SquaredError(rows.targets.to_vec());
        Ok(FittedHistGradientBoostingRegressor {
            ensemble: Ensemble::fit(
                &self.settings,
                rows.records.view(),
                &objective,
                &rows.weights,
            )?,
        })
    }
}

/// Validated training rows with positive weights that average one.
pub(super) struct TrainingRows<'a, Target: Clone> {
    pub(super) records: Cow<'a, ndarray::Array2<f64>>,
    pub(super) targets: Array1<Target>,
    pub(super) weights: Vec<f64>,
}

impl<Target: Clone> TrainingRows<'_, Target> {
    pub(super) fn new(
        records: ArrayView2<'_, f64>,
        targets: ArrayView1<'_, Target>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self> {
        validate_features_allow_nan(records)?;
        if records.nrows() != targets.len() {
            return Err(MlError::MismatchedSampleCount {
                feature_rows: records.nrows(),
                target_count: targets.len(),
            });
        }
        validate_sample_weights(weights, records.nrows())?;
        let kept: Vec<usize> = (0..weights.len())
            .filter(|&row| weights[row] > 0.0)
            .collect();
        let weights = weights.select(Axis(0), &kept);
        #[allow(clippy::cast_precision_loss)]
        let scale = kept.len() as f64 / weights.sum();
        Ok(Self {
            records: Cow::Owned(records.select(Axis(0), &kept)),
            targets: targets.select(Axis(0), &kept),
            weights: weights.iter().map(|weight| weight * scale).collect(),
        })
    }
}

impl<Data: Samples<Target = f64>> Fit<&Data, ()> for HistGradientBoostingRegressor {
    type Fitted = FittedHistGradientBoostingRegressor;

    fn fit(&self, dataset: &Data, (): ()) -> Result<Self::Fitted> {
        Self::fit(self, dataset)
    }
}

impl<Data: Samples<Target = f64>> FitWeighted<&Data, ()> for HistGradientBoostingRegressor {
    fn fit_weighted(
        &self,
        dataset: &Data,
        (): (),
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self::Fitted> {
        Self::fit_weighted(self, dataset, weights)
    }
}

/// Trees learned by [`HistGradientBoostingRegressor`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FittedHistGradientBoostingRegressor {
    ensemble: Ensemble,
}

impl FittedHistGradientBoostingRegressor {
    ensemble_accessors!();

    /// Predicts continuous targets; `NaN` marks a missing value.
    ///
    /// # Errors
    ///
    /// Returns an error when features are empty, infinite, have the wrong
    /// column count, or produce a non-finite prediction.
    pub fn predict(&self, records: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        Ok(self.ensemble.scores(records)?.column(0).to_owned())
    }
}

impl<'a> Predict<ArrayView2<'a, f64>> for FittedHistGradientBoostingRegressor {
    type Output = Array1<f64>;

    fn predict(&self, features: ArrayView2<'a, f64>) -> Result<Self::Output> {
        Self::predict(self, features)
    }
}
