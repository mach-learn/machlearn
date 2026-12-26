// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::{
    ensemble::{
        common::{validate_n_estimators, with_unit_mean},
        gradient_boosting_classifier::MINIMUM_LEAF_HESSIAN,
        gradient_boosting_regressor::validate_learning_rate,
    },
    tree::{
        Criterion, GrowthLimits, Moments, Node, VarianceCriterion, build_tree,
        validate_min_samples_leaf, validate_min_samples_split,
    },
};
use machlearn_core::core::{
    ClassWeight, Dataset, Fit, FitWeighted, MlError, Predict, PredictProbabilities, Result,
    validate_feature_count, validate_features, weighted_rows,
};

const DEFAULT_N_ESTIMATORS: usize = 100;
const DEFAULT_LEARNING_RATE: f64 = 0.1;
const DEFAULT_MAX_DEPTH: Option<usize> = Some(3);

/// Configures gradient-boosted decision-tree classification for three or more
/// classes.
///
/// Every class has its own decision score, and a softmax over the scores gives
/// the class probabilities. Each boosting round grows one shallow regression
/// tree per class, fitted to the residual between that class's 0/1 indicator
/// and its current probability (the negative gradient of multiclass log loss).
/// Every leaf predicts a single Newton-Raphson step computed from the
/// residuals and Hessians of its samples, scaled by `learning_rate`.
///
/// Classes are stored in sorted order. Use
/// [`crate::ensemble::GradientBoostingClassifier`] for two classes.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MulticlassGradientBoostingClassifier {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    class_weight: ClassWeight,
}

impl Default for MulticlassGradientBoostingClassifier {
    fn default() -> Self {
        Self {
            n_estimators: DEFAULT_N_ESTIMATORS,
            learning_rate: DEFAULT_LEARNING_RATE,
            max_depth: DEFAULT_MAX_DEPTH,
            min_samples_split: 2,
            min_samples_leaf: 1,
            class_weight: ClassWeight::Uniform,
        }
    }
}

impl MulticlassGradientBoostingClassifier {
    /// Creates a multiclass gradient-boosting classifier with 100 rounds of
    /// depth-3 trees and a learning rate of `0.1`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n_estimators: DEFAULT_N_ESTIMATORS,
            learning_rate: DEFAULT_LEARNING_RATE,
            max_depth: DEFAULT_MAX_DEPTH,
            min_samples_split: 2,
            min_samples_leaf: 1,
            class_weight: ClassWeight::Uniform,
        }
    }

    /// Sets the number of boosting rounds, each of which grows one tree per
    /// class.
    ///
    /// # Errors
    ///
    /// Returns an error when `n_estimators` is zero.
    pub fn with_n_estimators(mut self, n_estimators: usize) -> Result<Self> {
        validate_n_estimators(n_estimators)?;
        self.n_estimators = n_estimators;
        Ok(self)
    }

    /// Sets the shrinkage applied to every tree's contribution to the
    /// ensemble's decision scores.
    ///
    /// # Errors
    ///
    /// Returns an error when `learning_rate` is non-positive, NaN, or
    /// infinite.
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Result<Self> {
        validate_learning_rate(learning_rate)?;
        self.learning_rate = learning_rate;
        Ok(self)
    }

    /// Limits how many splits may occur along any root-to-leaf path of every
    /// tree.
    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: Option<usize>) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Sets the minimum number of samples a node must have to be split, in
    /// every tree.
    ///
    /// # Errors
    ///
    /// Returns an error when `min_samples_split` is less than two.
    pub fn with_min_samples_split(mut self, min_samples_split: usize) -> Result<Self> {
        validate_min_samples_split(min_samples_split)?;
        self.min_samples_split = min_samples_split;
        Ok(self)
    }

    /// Sets the minimum number of samples every leaf must retain, in every
    /// tree.
    ///
    /// # Errors
    ///
    /// Returns an error when `min_samples_leaf` is zero.
    pub fn with_min_samples_leaf(mut self, min_samples_leaf: usize) -> Result<Self> {
        validate_min_samples_leaf(min_samples_leaf)?;
        self.min_samples_leaf = min_samples_leaf;
        Ok(self)
    }

    /// Sets how much each class counts during training.
    ///
    /// [`ClassWeight::Balanced`] keeps a rare class from being drowned out by
    /// a frequent one. It is recomputed from the training rows of every fit,
    /// so it also applies within each cross-validation fold.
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

    /// Returns the configured number of boosting rounds.
    #[must_use]
    pub const fn n_estimators(self) -> usize {
        self.n_estimators
    }

    /// Returns the configured learning rate.
    #[must_use]
    pub const fn learning_rate(self) -> f64 {
        self.learning_rate
    }

    /// Returns the configured depth limit.
    #[must_use]
    pub const fn max_depth(self) -> Option<usize> {
        self.max_depth
    }

    /// Returns the configured minimum split sample count.
    #[must_use]
    pub const fn min_samples_split(self) -> usize {
        self.min_samples_split
    }

    /// Returns the configured minimum leaf sample count.
    #[must_use]
    pub const fn min_samples_leaf(self) -> usize {
        self.min_samples_leaf
    }

    /// Fits one gradient-boosted ensemble per class, jointly minimizing
    /// multiclass log loss.
    ///
    /// Labels may be any cloneable ordered type. At least three distinct
    /// classes must occur in the training targets.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid estimator count, learning rate,
    /// minimum split, or minimum leaf sample count, for a target collection
    /// with fewer than three classes, or when features are empty or
    /// non-finite.
    pub fn fit<Label>(
        &self,
        dataset: &Dataset<Label>,
    ) -> Result<FittedMulticlassGradientBoostingClassifier<Label>>
    where
        Label: Clone + Ord,
    {
        self.fit_rows(dataset, Array1::ones(dataset.n_samples()))
    }

    /// Fits like [`Self::fit`], but lets each training row count according to
    /// its entry in `weights`.
    ///
    /// Only relative weights matter. `min_samples_split` and
    /// `min_samples_leaf` still count rows, not weight. Rows with a weight of
    /// zero are ignored, as if they were absent.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::fit`], and an error when the weight
    /// count differs from the row count, a weight is negative or non-finite,
    /// or the weights do not have a positive, finite sum.
    pub fn fit_weighted<Label>(
        &self,
        dataset: &Dataset<Label>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<FittedMulticlassGradientBoostingClassifier<Label>>
    where
        Label: Clone + Ord,
    {
        let (dataset, weights) = weighted_rows(dataset, weights)?;
        self.fit_rows(&dataset, weights)
    }

    /// Fits rows whose weights are all positive.
    fn fit_rows<Label>(
        &self,
        dataset: &Dataset<Label>,
        weights: Array1<f64>,
    ) -> Result<FittedMulticlassGradientBoostingClassifier<Label>>
    where
        Label: Clone + Ord,
    {
        validate_n_estimators(self.n_estimators)?;
        validate_learning_rate(self.learning_rate)?;
        validate_min_samples_split(self.min_samples_split)?;
        validate_min_samples_leaf(self.min_samples_leaf)?;
        validate_features(dataset.records())?;

        let classes = sorted_multiclass_targets(dataset)?;
        let weights = self.class_weight.apply(dataset.targets(), weights);
        // Leaf Hessians are compared with an absolute threshold, so keep their
        // scale independent of the scale of the weights.
        let weights = with_unit_mean(weights);
        let n_classes = classes.len();
        let n_samples = dataset.n_samples();
        let mut indicators = Array2::<f64>::zeros((n_samples, n_classes));
        for (row, label) in dataset.targets().iter().enumerate() {
            indicators[[row, classes.binary_search(label).unwrap_or(0)]] = 1.0;
        }

        let initial_scores = centered_log_priors(&indicators, &weights);
        let limits = GrowthLimits {
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
        };
        #[allow(clippy::cast_precision_loss)]
        let class_count = n_classes as f64;
        let newton_scale = (class_count - 1.0) / class_count;

        let mut scores = Array2::from_shape_fn((n_samples, n_classes), |(_row, class_index)| {
            initial_scores[class_index]
        });
        let mut rounds = Vec::with_capacity(self.n_estimators);
        for _round in 0..self.n_estimators {
            // Every tree of a round sees the probabilities from before it.
            let probabilities = softmax(scores.clone());
            let mut trees = Vec::with_capacity(n_classes);
            for class_index in 0..n_classes {
                let probability = probabilities.column(class_index);
                let residuals = &indicators.column(class_index) - &probability;
                let hessians = probability.mapv(|value| value * (1.0 - value));
                let criterion = NewtonCriterion {
                    variance: VarianceCriterion {
                        targets: &residuals,
                        weights: weights.view(),
                    },
                    hessians: &hessians,
                    scale: newton_scale,
                };
                let tree = build_tree(
                    dataset.records(),
                    (0..n_samples).collect(),
                    0,
                    &limits,
                    &criterion,
                    &mut |n_features| (0..n_features).collect(),
                );
                add_tree(
                    &mut scores,
                    class_index,
                    self.learning_rate,
                    &tree,
                    dataset.records(),
                );
                trees.push(tree);
            }
            rounds.push(trees);
        }

        Ok(FittedMulticlassGradientBoostingClassifier {
            rounds,
            initial_scores,
            learning_rate: self.learning_rate,
            n_features: dataset.n_features(),
            classes,
        })
    }
}

impl<Label> Fit<&Dataset<Label>, ()> for MulticlassGradientBoostingClassifier
where
    Label: Clone + Ord,
{
    type Fitted = FittedMulticlassGradientBoostingClassifier<Label>;

    fn fit(&self, dataset: &Dataset<Label>, (): ()) -> Result<Self::Fitted> {
        Self::fit(self, dataset)
    }
}

impl<Label> FitWeighted<&Dataset<Label>, ()> for MulticlassGradientBoostingClassifier
where
    Label: Clone + Ord,
{
    fn fit_weighted(
        &self,
        dataset: &Dataset<Label>,
        (): (),
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self::Fitted> {
        Self::fit_weighted(self, dataset, weights)
    }
}

/// Splits on residual variance, but predicts a Newton-Raphson step in each
/// leaf, because a mean residual is only the right update for squared error.
struct NewtonCriterion<'a> {
    variance: VarianceCriterion<'a>,
    hessians: &'a Array1<f64>,
    /// `(n_classes - 1) / n_classes`, which accounts for the class scores
    /// being defined only up to a shared constant.
    scale: f64,
}

impl Criterion for NewtonCriterion<'_> {
    type Leaf = f64;
    type Statistics = Moments;

    fn empty(&self) -> Moments {
        self.variance.empty()
    }

    fn add(&self, statistics: &mut Moments, row: usize) {
        self.variance.add(statistics, row);
    }

    fn weight(&self, statistics: &Moments) -> f64 {
        self.variance.weight(statistics)
    }

    fn impurity(&self, statistics: &Moments) -> f64 {
        self.variance.impurity(statistics)
    }

    fn leaf(&self, rows: &[usize]) -> f64 {
        let VarianceCriterion { targets, weights } = self.variance;
        let gradient: f64 = rows.iter().map(|&row| weights[row] * targets[row]).sum();
        let hessian: f64 = rows
            .iter()
            .map(|&row| weights[row] * self.hessians[row])
            .sum();
        if hessian > MINIMUM_LEAF_HESSIAN {
            self.scale * gradient / hessian
        } else {
            0.0
        }
    }
}

/// Per-class ensembles learned by [`MulticlassGradientBoostingClassifier`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FittedMulticlassGradientBoostingClassifier<Label> {
    /// One tree per class, in class order, for every boosting round.
    rounds: Vec<Vec<Node<f64>>>,
    initial_scores: Array1<f64>,
    learning_rate: f64,
    n_features: usize,
    classes: Vec<Label>,
}

impl<Label> FittedMulticlassGradientBoostingClassifier<Label> {
    /// Returns classes in score- and probability-column order.
    #[must_use]
    pub fn classes(&self) -> &[Label] {
        &self.classes
    }

    /// Returns the number of learned classes.
    #[must_use]
    pub fn n_classes(&self) -> usize {
        self.classes.len()
    }

    /// Returns the number of input features seen during fitting.
    #[must_use]
    pub const fn n_features(&self) -> usize {
        self.n_features
    }

    /// Returns the number of boosting rounds. The ensemble holds
    /// [`Self::n_classes`] trees per round.
    #[must_use]
    pub fn n_estimators(&self) -> usize {
        self.rounds.len()
    }

    /// Returns the configured learning rate.
    #[must_use]
    pub const fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Computes one unnormalized score per row and class.
    ///
    /// Column order matches [`Self::classes`].
    ///
    /// # Errors
    ///
    /// Returns an error when features are empty, non-finite, have the wrong
    /// column count, or produce a non-finite score.
    pub fn decision_function(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        validate_features(records)?;
        validate_feature_count(records.ncols(), self.n_features)?;

        let mut scores = Array2::from_shape_fn(
            (records.nrows(), self.n_classes()),
            |(_row, class_index)| self.initial_scores[class_index],
        );
        for trees in &self.rounds {
            for (class_index, tree) in trees.iter().enumerate() {
                add_tree(&mut scores, class_index, self.learning_rate, tree, records);
            }
        }
        if let Some(((index, _class_index), _score)) = scores
            .indexed_iter()
            .find(|(_position, score)| !score.is_finite())
        {
            return Err(MlError::NonFinitePrediction { index });
        }
        Ok(scores)
    }

    /// Predicts normalized probabilities, one column per class.
    ///
    /// Column order matches [`Self::classes`].
    ///
    /// # Errors
    ///
    /// Returns the same feature and numerical errors as [`Self::decision_function`].
    pub fn predict_probabilities(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self.decision_function(records).map(softmax)
    }
}

impl<Label> FittedMulticlassGradientBoostingClassifier<Label>
where
    Label: Clone,
{
    /// Predicts the highest-scoring class for every row.
    ///
    /// Ties are resolved in favor of the smallest sorted class.
    ///
    /// # Errors
    ///
    /// Returns the same feature and numerical errors as [`Self::decision_function`].
    pub fn predict(&self, records: ArrayView2<'_, f64>) -> Result<Array1<Label>> {
        let scores = self.decision_function(records)?;
        Ok(Array1::from_iter(scores.rows().into_iter().map(|row| {
            let mut best_class = 0;
            for class_index in 1..self.n_classes() {
                if row[class_index] > row[best_class] {
                    best_class = class_index;
                }
            }
            self.classes[best_class].clone()
        })))
    }
}

impl<'a, Label> Predict<ArrayView2<'a, f64>> for FittedMulticlassGradientBoostingClassifier<Label>
where
    Label: Clone,
{
    type Output = Array1<Label>;

    fn predict(&self, features: ArrayView2<'a, f64>) -> Result<Self::Output> {
        Self::predict(self, features)
    }
}

impl<Label> PredictProbabilities for FittedMulticlassGradientBoostingClassifier<Label>
where
    Label: Clone,
{
    type Label = Label;

    fn classes(&self) -> &[Self::Label] {
        Self::classes(self)
    }

    fn predict_probabilities(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        Self::predict_probabilities(self, records)
    }
}

/// Adds a tree's scaled predictions to one class's score column.
fn add_tree(
    scores: &mut Array2<f64>,
    class_index: usize,
    learning_rate: f64,
    tree: &Node<f64>,
    records: ArrayView2<'_, f64>,
) {
    for (score, row) in scores
        .column_mut(class_index)
        .iter_mut()
        .zip(records.rows())
    {
        *score += learning_rate * tree.leaf_for(row);
    }
}

/// Log weighted class frequencies, shifted to sum to zero.
///
/// The shift leaves the softmax unchanged and picks one of the equivalent
/// score vectors, the same one `scikit-learn` uses.
fn centered_log_priors(indicators: &Array2<f64>, weights: &Array1<f64>) -> Array1<f64> {
    let total_weight = weights.sum();
    let log_priors = Array1::from_iter(
        indicators
            .columns()
            .into_iter()
            .map(|c| (c.dot(weights) / total_weight).ln()),
    );
    #[allow(clippy::cast_precision_loss)]
    let mean = log_priors.sum() / log_priors.len() as f64;
    log_priors - mean
}

/// Normalizes every row of scores into probabilities.
///
/// Scores are shifted so the largest is zero, which keeps the exponentials
/// from overflowing.
fn softmax(mut scores: Array2<f64>) -> Array2<f64> {
    for mut row in scores.rows_mut() {
        let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        row.mapv_inplace(|score| (score - maximum).exp());
        let total = row.sum();
        row.mapv_inplace(|value| value / total);
    }
    scores
}

fn sorted_multiclass_targets<Label>(dataset: &Dataset<Label>) -> Result<Vec<Label>>
where
    Label: Clone + Ord,
{
    let mut classes = dataset.targets().to_vec();
    classes.sort_unstable();
    classes.dedup();
    if classes.len() < 3 {
        return Err(MlError::ExpectedMulticlassTargets {
            class_count: classes.len(),
        });
    }
    Ok(classes)
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::softmax;

    #[test]
    fn softmax_is_stable_for_extreme_scores() {
        let probabilities = softmax(array![[1_000.0, 1_000.0, -1_000.0], [-1.0e6, 0.0, -1.0e6]]);
        assert_eq!(probabilities, array![[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]]);
    }
}
