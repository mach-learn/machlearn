//! Adapters for scoring classifiers by their probabilities.

// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use machlearn_core::core::{Fit, FitWeighted, MlError, Predict, PredictProbabilities, Result};

/// Makes model-selection functions score a classifier by its probabilities
/// instead of its predicted labels.
///
/// Wrap the classifier in this type and the metric in [`probability_scorer`],
/// or in [`probability_scorer_with_weights`] for the functions that take
/// sample weights. Both must be used together. This works with
/// [`super::cross_validate`], the hyperparameter searches, the score curves,
/// and the weighted and parallel versions of each.
///
/// A class missing from a fold's training rows has no probability column, so
/// scoring test rows of that class fails. [`super::StratifiedKFold`] avoids
/// this when every class has at least two rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbabilityEstimator<Estimator> {
    estimator: Estimator,
}

impl<Estimator> ProbabilityEstimator<Estimator> {
    /// Wraps an unfitted classifier.
    #[must_use]
    pub const fn new(estimator: Estimator) -> Self {
        Self { estimator }
    }
}

impl<X, Y, Estimator: Fit<X, Y>> Fit<X, Y> for ProbabilityEstimator<Estimator> {
    type Fitted = FittedProbabilityEstimator<Estimator::Fitted>;

    fn fit(&self, features: X, targets: Y) -> Result<Self::Fitted> {
        let model = self.estimator.fit(features, targets)?;
        Ok(FittedProbabilityEstimator::new(model))
    }
}

impl<X, Y, Estimator: FitWeighted<X, Y>> FitWeighted<X, Y> for ProbabilityEstimator<Estimator> {
    fn fit_weighted(
        &self,
        features: X,
        targets: Y,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self::Fitted> {
        let model = self.estimator.fit_weighted(features, targets, weights)?;
        Ok(FittedProbabilityEstimator::new(model))
    }
}

/// A fitted classifier whose predictions are its class probabilities.
///
/// [`ProbabilityEstimator`] produces this. Wrap a fitted classifier, or a
/// reference to one, directly to use it with
/// [`crate::inspection::permutation_importance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FittedProbabilityEstimator<Model> {
    model: Model,
}

impl<Model> FittedProbabilityEstimator<Model> {
    /// Wraps a fitted classifier.
    #[must_use]
    pub const fn new(model: Model) -> Self {
        Self { model }
    }
}

impl<Model> Predict<ArrayView2<'_, f64>> for FittedProbabilityEstimator<Model>
where
    Model: PredictProbabilities,
    Model::Label: Clone,
{
    /// A single element that holds the probabilities of every row.
    type Output = Array1<ClassProbabilities<Model::Label>>;

    fn predict(&self, features: ArrayView2<'_, f64>) -> Result<Self::Output> {
        Ok(Array1::from_vec(vec![ClassProbabilities {
            probabilities: self.model.predict_probabilities(features)?,
            classes: self.model.classes().to_vec(),
        }]))
    }
}

/// The class probabilities a model predicted for a set of rows.
///
/// [`probability_scorer`] unpacks this for a metric, so it is rarely needed
/// directly.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassProbabilities<Label> {
    probabilities: Array2<f64>,
    classes: Vec<Label>,
}

impl<Label> ClassProbabilities<Label> {
    /// Returns one row per record and one column per class.
    #[must_use]
    pub fn probabilities(&self) -> ArrayView2<'_, f64> {
        self.probabilities.view()
    }

    /// Returns the class of every column, in sorted order.
    #[must_use]
    pub fn classes(&self) -> &[Label] {
        &self.classes
    }
}

/// Turns a metric on probabilities into a scorer for a
/// [`ProbabilityEstimator`].
///
/// `metric` receives the actual labels, the probability matrix, and the class
/// of every column. `multiclass_log_loss` and `roc_auc_score_ovr` have that
/// shape already, and work for two classes as well as for more.
pub fn probability_scorer<Label, Metric>(
    metric: Metric,
) -> impl Fn(ArrayView1<'_, Label>, ArrayView1<'_, ClassProbabilities<Label>>) -> Result<f64>
where
    Metric: Fn(ArrayView1<'_, Label>, ArrayView2<'_, f64>, &[Label]) -> Result<f64>,
{
    move |actual, predicted| {
        let predicted = single(&predicted)?;
        metric(actual, predicted.probabilities(), predicted.classes())
    }
}

/// Turns a weighted metric on probabilities into a scorer for a
/// [`ProbabilityEstimator`].
///
/// This is [`probability_scorer`] for the functions that take sample weights.
/// `metric` receives the weights of the scored rows last, as
/// `multiclass_log_loss_with_weights` and `roc_auc_score_ovr_with_weights`
/// expect.
pub fn probability_scorer_with_weights<Label, Metric>(
    metric: Metric,
) -> impl Fn(
    ArrayView1<'_, Label>,
    ArrayView1<'_, ClassProbabilities<Label>>,
    ArrayView1<'_, f64>,
) -> Result<f64>
where
    Metric: Fn(
        ArrayView1<'_, Label>,
        ArrayView2<'_, f64>,
        &[Label],
        ArrayView1<'_, f64>,
    ) -> Result<f64>,
{
    move |actual, predicted, weights| {
        let predicted = single(&predicted)?;
        metric(
            actual,
            predicted.probabilities(),
            predicted.classes(),
            weights,
        )
    }
}

fn single<'a, Label>(
    predicted: &'a ArrayView1<'_, ClassProbabilities<Label>>,
) -> Result<&'a ClassProbabilities<Label>> {
    predicted.first().ok_or(MlError::EmptyMetricInput)
}
