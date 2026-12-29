// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::{
    boosting::{Ensemble, Objective, ensemble_accessors, sigmoid, softmax},
    regressor::TrainingRows,
    settings::{EarlyStopping, Settings, shared_options},
};
use machlearn_core::core::{
    ClassWeight, Fit, FitWeighted, MlError, Predict, PredictProbabilities, Result, Samples,
};

/// Configures histogram-based gradient-boosted classification of two or more
/// classes, by log loss.
///
/// Features are binned and trees grown as described for
/// [`crate::ensemble::HistGradientBoostingRegressor`], including missing
/// values. Two classes get one tree per iteration; more classes get one tree
/// per class. Classes are stored in sorted order.
///
/// ```
/// use machlearn_trees::ensemble::HistGradientBoostingClassifier;
/// use ndarray::array;
///
/// let records = array![[1.0], [2.0], [8.0], [9.0], [f64::NAN], [f64::NAN]];
/// let targets = array!["low", "low", "high", "high", "none", "none"];
/// let model = HistGradientBoostingClassifier::new()
///     .with_min_samples_leaf(1)?
///     .fit_with_missing(records.view(), targets.view())?;
/// assert_eq!(model.predict(records.view())?, targets);
/// # Ok::<(), machlearn_core::core::MlError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HistGradientBoostingClassifier {
    settings: Settings,
    class_weight: ClassWeight,
}

shared_options!(HistGradientBoostingClassifier);

impl Default for HistGradientBoostingClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl HistGradientBoostingClassifier {
    /// Creates a classifier with up to 100 iterations of 31-leaf trees, a
    /// learning rate of `0.1`, and no early stopping.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            settings: Settings::DEFAULT,
            class_weight: ClassWeight::Uniform,
        }
    }

    /// Sets how much each class counts during training.
    #[must_use]
    pub const fn with_class_weight(mut self, class_weight: ClassWeight) -> Self {
        self.class_weight = class_weight;
        self
    }

    /// Returns the configured class weighting.
    #[must_use]
    pub const fn class_weight(self) -> ClassWeight {
        self.class_weight
    }

    /// Fits a dataset, which has no missing values.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::fit_with_missing`].
    pub fn fit<Data: Samples>(
        &self,
        dataset: &Data,
    ) -> Result<FittedHistGradientBoostingClassifier<Data::Target>>
    where
        Data::Target: Clone + Ord,
    {
        self.fit_with_missing(dataset.records(), dataset.targets())
    }

    /// Fits like [`Self::fit`], but lets each row count according to its entry
    /// in `weights`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::fit_with_missing_weighted`].
    pub fn fit_weighted<Data: Samples>(
        &self,
        dataset: &Data,
        weights: ArrayView1<'_, f64>,
    ) -> Result<FittedHistGradientBoostingClassifier<Data::Target>>
    where
        Data::Target: Clone + Ord,
    {
        self.fit_with_missing_weighted(dataset.records(), dataset.targets(), weights)
    }

    /// Fits `records`, in which `NaN` marks a missing value.
    ///
    /// # Errors
    ///
    /// Returns an error when the records are empty or contain an infinity, the
    /// target count differs from the row count, fewer than two classes occur,
    /// or there are too few rows to hold any out for early stopping.
    pub fn fit_with_missing<Label>(
        &self,
        records: ArrayView2<'_, f64>,
        targets: ArrayView1<'_, Label>,
    ) -> Result<FittedHistGradientBoostingClassifier<Label>>
    where
        Label: Clone + Ord,
    {
        self.fit_with_missing_weighted(records, targets, Array1::ones(records.nrows()).view())
    }

    /// Fits like [`Self::fit_with_missing`], but lets each row count according
    /// to its entry in `weights`.
    ///
    /// Only relative weights matter. Feature bins and `min_samples_leaf` count
    /// rows, not weight. Rows with a weight of zero are ignored, as are
    /// classes found only in those rows.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::fit_with_missing`], and an error when the
    /// weights do not match the rows or are not usable.
    pub fn fit_with_missing_weighted<Label>(
        &self,
        records: ArrayView2<'_, f64>,
        targets: ArrayView1<'_, Label>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<FittedHistGradientBoostingClassifier<Label>>
    where
        Label: Clone + Ord,
    {
        let rows = TrainingRows::new(records, targets, weights)?;
        let mut classes = rows.targets.to_vec();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return Err(MlError::InsufficientClasses {
                required: 2,
                actual: classes.len(),
            });
        }
        let encoded = rows
            .targets
            .iter()
            .map(|label| classes.binary_search(label).unwrap_or(0))
            .collect();
        // Class weighting keeps the total, so the weights still average one.
        let weights = self
            .class_weight
            .apply(rows.targets.view(), Array1::from_vec(rows.weights));
        let objective = Objective::LogLoss {
            classes: encoded,
            count: classes.len(),
        };
        Ok(FittedHistGradientBoostingClassifier {
            ensemble: Ensemble::fit(
                &self.settings,
                rows.records.view(),
                &objective,
                &weights.to_vec(),
            )?,
            classes,
        })
    }
}

impl<Data: Samples> Fit<&Data, ()> for HistGradientBoostingClassifier
where
    Data::Target: Clone + Ord,
{
    type Fitted = FittedHistGradientBoostingClassifier<Data::Target>;

    fn fit(&self, dataset: &Data, (): ()) -> Result<Self::Fitted> {
        Self::fit(self, dataset)
    }
}

impl<Data: Samples> FitWeighted<&Data, ()> for HistGradientBoostingClassifier
where
    Data::Target: Clone + Ord,
{
    fn fit_weighted(
        &self,
        dataset: &Data,
        (): (),
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self::Fitted> {
        Self::fit_weighted(self, dataset, weights)
    }
}

/// Trees learned by [`HistGradientBoostingClassifier`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FittedHistGradientBoostingClassifier<Label> {
    ensemble: Ensemble,
    classes: Vec<Label>,
}

impl<Label> FittedHistGradientBoostingClassifier<Label> {
    ensemble_accessors!();

    /// Returns the classes in sorted order.
    #[must_use]
    pub fn classes(&self) -> &[Label] {
        &self.classes
    }

    /// Computes the raw scores of every row; `NaN` marks a missing value.
    ///
    /// With two classes there is one column, the log-odds of the second class.
    /// Otherwise there is one column per class.
    ///
    /// # Errors
    ///
    /// Returns an error when features are empty, infinite, have the wrong
    /// column count, or produce a non-finite score.
    pub fn decision_function(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self.ensemble.scores(records)
    }

    /// Predicts one probability column per class, in the order of
    /// [`Self::classes`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decision_function`].
    pub fn predict_probabilities(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let scores = self.decision_function(records)?;
        let mut probabilities = Array2::zeros((scores.nrows(), self.classes.len()));
        for (mut probability, score) in probabilities.rows_mut().into_iter().zip(scores.rows()) {
            if self.classes.len() == 2 {
                let positive = sigmoid(score[0]);
                probability[0] = 1.0 - positive;
                probability[1] = positive;
            } else {
                let mut values = score.to_vec();
                softmax(&mut values);
                probability.assign(&Array1::from_vec(values));
            }
        }
        Ok(probabilities)
    }
}

impl<Label> FittedHistGradientBoostingClassifier<Label>
where
    Label: Clone,
{
    /// Predicts the most probable class of every row.
    ///
    /// With two classes, a probability of one half goes to the second class,
    /// as in [`crate::ensemble::GradientBoostingClassifier`]. With more, ties
    /// go to the smallest class.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decision_function`].
    pub fn predict(&self, records: ArrayView2<'_, f64>) -> Result<Array1<Label>> {
        let scores = self.decision_function(records)?;
        Ok(Array1::from_iter(scores.rows().into_iter().map(|row| {
            let class = if self.classes.len() == 2 {
                usize::from(row[0] >= 0.0)
            } else {
                (1..row.len()).fold(
                    0,
                    |best, next| if row[next] > row[best] { next } else { best },
                )
            };
            self.classes[class].clone()
        })))
    }
}

impl<'a, Label> Predict<ArrayView2<'a, f64>> for FittedHistGradientBoostingClassifier<Label>
where
    Label: Clone,
{
    type Output = Array1<Label>;

    fn predict(&self, features: ArrayView2<'a, f64>) -> Result<Self::Output> {
        Self::predict(self, features)
    }
}

impl<Label> PredictProbabilities for FittedHistGradientBoostingClassifier<Label> {
    type Label = Label;

    fn classes(&self) -> &[Self::Label] {
        Self::classes(self)
    }

    fn predict_probabilities(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        Self::predict_probabilities(self, records)
    }
}
