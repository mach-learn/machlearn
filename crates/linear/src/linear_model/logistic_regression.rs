// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::linear_model::{
    common::{predict_linear, sigmoid},
    convergence::ConvergenceReport,
};
use machlearn_core::core::{
    ClassWeight, Dataset, Fit, FitWeighted, MlError, Predict, PredictProbabilities, Result,
    validate_features, weighted_rows,
};
use machlearn_core::solver::solve_least_squares;

const DEFAULT_MAX_ITERATIONS: usize = 100;
const DEFAULT_TOLERANCE: f64 = 1.0e-10;
const MINIMUM_WEIGHT: f64 = 1.0e-12;

/// Configures L2-regularized binary logistic regression.
///
/// Classes are stored in sorted order. The first class is treated as negative
/// and the second as positive, making class assignment deterministic even when
/// training rows are reordered.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogisticRegression {
    alpha: f64,
    fit_intercept: bool,
    max_iterations: usize,
    tolerance: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    class_weight: ClassWeight,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            tolerance: DEFAULT_TOLERANCE,
            class_weight: ClassWeight::Uniform,
        }
    }
}

impl LogisticRegression {
    /// Creates a binary logistic classifier with unit L2 regularization.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            tolerance: DEFAULT_TOLERANCE,
            class_weight: ClassWeight::Uniform,
        }
    }

    /// Sets the L2 regularization strength.
    ///
    /// The intercept is never regularized. A value of zero disables
    /// regularization and therefore requires a full-rank training design.
    ///
    /// # Errors
    ///
    /// Returns an error when `alpha` is negative, NaN, or infinite.
    pub fn with_regularization(mut self, alpha: f64) -> Result<Self> {
        validate_alpha(alpha)?;
        self.alpha = alpha;
        Ok(self)
    }

    /// Enables or disables intercept fitting.
    #[must_use]
    pub const fn with_intercept(mut self, enabled: bool) -> Self {
        self.fit_intercept = enabled;
        self
    }

    /// Sets the maximum number of iteratively reweighted least-squares
    /// iterations to attempt before reporting non-convergence.
    ///
    /// # Errors
    ///
    /// Returns an error when `max_iterations` is zero.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Result<Self> {
        validate_max_iterations(max_iterations)?;
        self.max_iterations = max_iterations;
        Ok(self)
    }

    /// Sets the convergence tolerance applied to the largest relative
    /// parameter change between iterations.
    ///
    /// # Errors
    ///
    /// Returns an error when `tolerance` is non-positive, NaN, or infinite.
    pub fn with_tolerance(mut self, tolerance: f64) -> Result<Self> {
        validate_tolerance(tolerance)?;
        self.tolerance = tolerance;
        Ok(self)
    }

    /// Returns the L2 regularization strength.
    #[must_use]
    pub const fn alpha(self) -> f64 {
        self.alpha
    }

    /// Returns whether an unpenalized intercept will be fitted.
    #[must_use]
    pub const fn fit_intercept(self) -> bool {
        self.fit_intercept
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

    /// Returns the configured iteration budget.
    #[must_use]
    pub const fn max_iterations(self) -> usize {
        self.max_iterations
    }

    /// Returns the configured convergence tolerance.
    #[must_use]
    pub const fn tolerance(self) -> f64 {
        self.tolerance
    }

    /// Fits a binary classifier using iteratively reweighted least squares.
    ///
    /// Labels may be any cloneable-ordered type. Exactly two distinct classes
    /// must occur in the training targets.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid regularization, an invalid iteration
    /// budget or tolerance, a target collection that does not contain
    /// exactly two classes, a rank-deficient unregularized design, a
    /// numerical failure, or failure to converge within the configured
    /// iteration budget.
    pub fn fit<Label>(&self, dataset: &Dataset<Label>) -> Result<FittedLogisticRegression<Label>>
    where
        Label: Clone + Ord,
    {
        self.fit_rows(dataset, Array1::ones(dataset.n_samples()))
    }

    /// Fits like [`Self::fit`], but lets each training row count according to
    /// its entry in `weights`.
    ///
    /// Weights scale the log loss but not the penalty, so doubling every
    /// weight has the same effect as halving the regularization strength. Rows
    /// with a weight of zero are ignored, as if they were absent.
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
    ) -> Result<FittedLogisticRegression<Label>>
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
    ) -> Result<FittedLogisticRegression<Label>>
    where
        Label: Clone + Ord,
    {
        validate_alpha(self.alpha)?;
        validate_max_iterations(self.max_iterations)?;
        validate_tolerance(self.tolerance)?;
        let classes = sorted_binary_classes(dataset)?;
        let weights = self.class_weight.apply(dataset.targets(), weights);
        let encoded = Array1::from_iter(
            dataset
                .targets()
                .iter()
                .map(|label| usize::from(label == &classes[1])),
        );
        let (parameters, convergence) = fit_parameters(
            dataset.records(),
            &encoded,
            &weights,
            self.fit_intercept,
            self.alpha,
            self.max_iterations,
            self.tolerance,
        )?;
        let (intercept, coefficient_start) = if self.fit_intercept {
            (parameters[0], 1)
        } else {
            (0.0, 0)
        };
        let coefficients = Array1::from_iter(parameters.iter().skip(coefficient_start).copied());
        Ok(FittedLogisticRegression {
            coefficients,
            intercept,
            alpha: self.alpha,
            classes,
            convergence,
        })
    }
}

impl<Label> Fit<&Dataset<Label>, ()> for LogisticRegression
where
    Label: Clone + Ord,
{
    type Fitted = FittedLogisticRegression<Label>;

    fn fit(&self, dataset: &Dataset<Label>, (): ()) -> Result<Self::Fitted> {
        Self::fit(self, dataset)
    }
}

impl<Label> FitWeighted<&Dataset<Label>, ()> for LogisticRegression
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

/// Parameters and class labels learned by [`LogisticRegression`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FittedLogisticRegression<Label> {
    coefficients: Array1<f64>,
    intercept: f64,
    alpha: f64,
    classes: Vec<Label>,
    convergence: ConvergenceReport,
}

impl<Label> FittedLogisticRegression<Label> {
    /// Returns one coefficient per input feature.
    #[must_use]
    pub const fn coefficients(&self) -> &Array1<f64> {
        &self.coefficients
    }

    /// Returns the fitted intercept, or zero when intercept fitting was disabled.
    #[must_use]
    pub const fn intercept(&self) -> f64 {
        self.intercept
    }

    /// Returns the regularization strength used during fitting.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Returns the two classes in negative-then-positive order.
    #[must_use]
    pub fn classes(&self) -> &[Label] {
        &self.classes
    }

    /// Returns the class represented by probability column zero.
    #[must_use]
    pub fn negative_class(&self) -> &Label {
        &self.classes[0]
    }

    /// Returns the class represented by probability column one.
    #[must_use]
    pub fn positive_class(&self) -> &Label {
        &self.classes[1]
    }

    /// Returns the number of input features seen during fitting.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.coefficients.len()
    }

    /// Returns how the iteratively reweighted least-squares solver converged.
    #[must_use]
    pub const fn convergence(&self) -> &ConvergenceReport {
        &self.convergence
    }

    /// Computes the linear decision score for every row.
    ///
    /// # Errors
    ///
    /// Returns an error when features are empty, non-finite, have the wrong
    /// column count, or produce a non-finite score.
    pub fn decision_function(&self, records: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        predict_linear(&self.coefficients, self.intercept, records)
    }

    /// Predicts positive-class probabilities for every row.
    ///
    /// # Errors
    ///
    /// Returns the same feature and numerical errors as [`Self::decision_function`].
    pub fn predict_positive_probabilities(
        &self,
        records: ArrayView2<'_, f64>,
    ) -> Result<Array1<f64>> {
        Ok(self.decision_function(records)?.mapv(sigmoid))
    }

    /// Predicts one probability column per class.
    ///
    /// Column order matches [`Self::classes`].
    ///
    /// # Errors
    ///
    /// Returns the same feature and numerical errors as [`Self::decision_function`].
    pub fn predict_probabilities(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let positive = self.predict_positive_probabilities(records)?;
        Ok(Array2::from_shape_fn(
            (positive.len(), 2),
            |(row, column)| {
                if column == 0 {
                    1.0 - positive[row]
                } else {
                    positive[row]
                }
            },
        ))
    }
}

impl<Label> FittedLogisticRegression<Label>
where
    Label: Clone,
{
    /// Predicts class labels using a positive-class threshold of one half.
    ///
    /// A probability equal to one half is assigned to the positive class.
    ///
    /// # Errors
    ///
    /// Returns the same feature and numerical errors as [`Self::decision_function`].
    pub fn predict(&self, records: ArrayView2<'_, f64>) -> Result<Array1<Label>> {
        self.predict_positive_probabilities(records)
            .map(|probabilities| {
                probabilities.mapv(|probability| {
                    if probability >= 0.5 {
                        self.classes[1].clone()
                    } else {
                        self.classes[0].clone()
                    }
                })
            })
    }
}

impl<'a, Label> Predict<ArrayView2<'a, f64>> for FittedLogisticRegression<Label>
where
    Label: Clone,
{
    type Output = Array1<Label>;

    fn predict(&self, features: ArrayView2<'a, f64>) -> Result<Self::Output> {
        Self::predict(self, features)
    }
}

impl<Label> PredictProbabilities for FittedLogisticRegression<Label>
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

fn sorted_binary_classes<Label>(dataset: &Dataset<Label>) -> Result<Vec<Label>>
where
    Label: Clone + Ord,
{
    let mut classes = dataset.targets().to_vec();
    classes.sort_unstable();
    classes.dedup();
    if classes.len() != 2 {
        return Err(MlError::ExpectedBinaryTargets {
            class_count: classes.len(),
        });
    }
    Ok(classes)
}

pub(super) fn fit_parameters(
    records: ArrayView2<'_, f64>,
    encoded: &Array1<usize>,
    sample_weights: &Array1<f64>,
    fit_intercept: bool,
    alpha: f64,
    max_iterations: usize,
    tolerance: f64,
) -> Result<(Array1<f64>, ConvergenceReport)> {
    validate_features(records)?;

    let offset = usize::from(fit_intercept);
    let parameter_count = records.ncols() + offset;
    let penalty_rows = if alpha > 0.0 { records.ncols() } else { 0 };
    let mut parameters = Array1::zeros(parameter_count);
    if fit_intercept {
        let positive_weight: f64 = encoded
            .iter()
            .zip(sample_weights)
            .filter(|(class, _weight)| **class == 1)
            .map(|(_class, weight)| weight)
            .sum();
        let positive_fraction = positive_weight / sample_weights.sum();
        parameters[0] = (positive_fraction / (1.0 - positive_fraction)).ln();
    }

    for iteration in 0..max_iterations {
        let mut design = Array2::zeros((records.nrows() + penalty_rows, parameter_count));
        let mut targets = Array1::zeros(records.nrows() + penalty_rows);

        for (row_index, row) in records.rows().into_iter().enumerate() {
            let mut score = if fit_intercept { parameters[0] } else { 0.0 };
            for (feature_index, &value) in row.iter().enumerate() {
                score += value * parameters[feature_index + offset];
            }
            if !score.is_finite() {
                return Err(MlError::NonFinitePrediction { index: row_index });
            }
            let probability = sigmoid(score);
            let weight = (probability * (1.0 - probability)).max(MINIMUM_WEIGHT);
            let square_root_weight = (weight * sample_weights[row_index]).sqrt();
            let target = if encoded[row_index] == 1 { 1.0 } else { 0.0 };
            let adjusted_target = score + (target - probability) / weight;

            if fit_intercept {
                design[[row_index, 0]] = square_root_weight;
            }
            for (feature_index, &value) in row.iter().enumerate() {
                design[[row_index, feature_index + offset]] = square_root_weight * value;
            }
            targets[row_index] = square_root_weight * adjusted_target;
        }

        if alpha > 0.0 {
            let penalty = alpha.sqrt();
            for feature_index in 0..records.ncols() {
                design[[records.nrows() + feature_index, feature_index + offset]] = penalty;
            }
        }

        let updated = solve_least_squares(design.view(), targets.view())?;
        let maximum_change = updated
            .iter()
            .zip(&parameters)
            .map(|(next, current)| (next - current).abs())
            .fold(0.0_f64, f64::max);
        let scale = updated
            .iter()
            .map(|value| value.abs())
            .fold(1.0_f64, f64::max);
        parameters = updated;
        if maximum_change <= tolerance * scale {
            return Ok((
                parameters,
                ConvergenceReport {
                    iterations: iteration + 1,
                    max_parameter_change: maximum_change,
                    tolerance,
                },
            ));
        }
    }

    Err(MlError::OptimizationDidNotConverge {
        iterations: max_iterations,
    })
}

pub(super) fn validate_alpha(alpha: f64) -> Result<()> {
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(MlError::InvalidRegularization(alpha));
    }
    Ok(())
}

pub(super) fn validate_max_iterations(max_iterations: usize) -> Result<()> {
    if max_iterations == 0 {
        return Err(MlError::InvalidMaxIterations(max_iterations));
    }
    Ok(())
}

pub(super) fn validate_tolerance(tolerance: f64) -> Result<()> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(MlError::InvalidTolerance(tolerance));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use crate::linear_model::common::sigmoid;

    #[test]
    fn sigmoid_is_stable_for_extreme_scores() {
        assert_abs_diff_eq!(sigmoid(0.0), 0.5);
        assert_abs_diff_eq!(sigmoid(1_000.0), 1.0);
        assert_abs_diff_eq!(sigmoid(-1_000.0), 0.0);
    }
}
