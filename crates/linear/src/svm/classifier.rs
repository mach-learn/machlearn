// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use super::{
    Kernel,
    solver::{Problem, solve},
};
use machlearn_core::core::{
    ClassWeight, Dataset, Fit, FitWeighted, MlError, Predict, Result, validate_feature_count,
    validate_features, validate_sample_weights,
};

pub(crate) const DEFAULT_TOLERANCE: f64 = 1.0e-3;
pub(crate) const DEFAULT_MAX_ITERATIONS: usize = 10_000_000;

/// Configures C-support vector classification.
///
/// More than two classes are handled one-vs-one: one binary machine is fitted
/// for every pair of classes, and they vote. Scale the features first, since
/// kernels depend on distances and dot products.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SupportVectorClassifier {
    c: f64,
    kernel: Kernel,
    tolerance: f64,
    max_iterations: usize,
    class_weight: ClassWeight,
}

impl Default for SupportVectorClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl SupportVectorClassifier {
    /// Creates a classifier with `C = 1` and an RBF kernel.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            c: 1.0,
            kernel: Kernel::Rbf {
                gamma: super::Gamma::Scale,
            },
            tolerance: DEFAULT_TOLERANCE,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            class_weight: ClassWeight::Uniform,
        }
    }

    /// Sets the penalty `C` on margin violations. Smaller values regularize
    /// more.
    ///
    /// # Errors
    ///
    /// Returns an error when `c` is non-positive, NaN, or infinite.
    pub fn with_c(mut self, c: f64) -> Result<Self> {
        validate_c(c)?;
        self.c = c;
        Ok(self)
    }

    /// Sets the kernel. Its parameters are checked when fitting.
    #[must_use]
    pub const fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// Sets the largest violation of the optimality conditions at which the
    /// solver stops.
    ///
    /// # Errors
    ///
    /// Returns an error when `tolerance` is non-positive, NaN, or infinite.
    pub fn with_tolerance(mut self, tolerance: f64) -> Result<Self> {
        validate_tolerance(tolerance)?;
        self.tolerance = tolerance;
        Ok(self)
    }

    /// Sets the solver's iteration budget for each pair of classes.
    ///
    /// # Errors
    ///
    /// Returns an error when `max_iterations` is zero.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Result<Self> {
        validate_max_iterations(max_iterations)?;
        self.max_iterations = max_iterations;
        Ok(self)
    }

    /// Sets how much each class counts during training.
    #[must_use]
    pub const fn with_class_weight(mut self, class_weight: ClassWeight) -> Self {
        self.class_weight = class_weight;
        self
    }

    /// Fits one machine for every pair of classes.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid kernel parameters, fewer than two target
    /// classes, a non-finite kernel value, or failure to converge within the
    /// iteration budget.
    pub fn fit<Label>(
        &self,
        dataset: &Dataset<Label>,
    ) -> Result<FittedSupportVectorClassifier<Label>>
    where
        Label: Clone + Ord,
    {
        self.fit_rows(dataset, Array1::ones(dataset.n_samples()))
    }

    /// Fits like [`Self::fit`], but scales each row's penalty by its entry in
    /// `weights`. Rows with a weight of zero are ignored.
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
    ) -> Result<FittedSupportVectorClassifier<Label>>
    where
        Label: Clone + Ord,
    {
        validate_sample_weights(weights, dataset.n_samples())?;
        self.fit_rows(dataset, weights.to_owned())
    }

    fn fit_rows<Label>(
        &self,
        dataset: &Dataset<Label>,
        weights: Array1<f64>,
    ) -> Result<FittedSupportVectorClassifier<Label>>
    where
        Label: Clone + Ord,
    {
        let records = dataset.records();
        let targets = dataset.targets();
        let kept: Vec<usize> = (0..dataset.n_samples())
            .filter(|&row| weights[row] > 0.0)
            .collect();
        let kept_targets = targets.select(Axis(0), &kept);
        let mut classes = kept_targets.to_vec();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return Err(MlError::InsufficientClasses {
                required: 2,
                actual: classes.len(),
            });
        }
        let weights = self
            .class_weight
            .apply(kept_targets.view(), weights.select(Axis(0), &kept));
        let kernel = self.kernel.resolve(records, &kept)?;

        // Coefficients of every pair, indexed by training row.
        let mut pairs = Vec::new();
        let mut is_support = vec![false; dataset.n_samples()];
        for first in 0..classes.len() {
            for second in first + 1..classes.len() {
                let mut rows = Vec::new();
                let mut signs = Vec::new();
                let mut upper = Vec::new();
                for (position, &row) in kept.iter().enumerate() {
                    let sign = if targets[row] == classes[first] {
                        -1.0
                    } else if targets[row] == classes[second] {
                        1.0
                    } else {
                        continue;
                    };
                    rows.push(row);
                    signs.push(sign);
                    upper.push(self.c * weights[position]);
                }
                let problem = Problem {
                    records,
                    rows: &rows,
                    kernel,
                    linear: vec![-1.0; rows.len()],
                    signs: signs.clone(),
                    upper,
                };
                let solution = solve(problem, self.tolerance, self.max_iterations)?;
                let coefficients: Vec<(usize, f64)> = rows
                    .iter()
                    .zip(solution.alphas.iter().zip(&signs))
                    .filter(|(_, (alpha, _))| **alpha > 0.0)
                    .map(|(&row, (alpha, sign))| (row, alpha * sign))
                    .collect();
                for &(row, _) in &coefficients {
                    is_support[row] = true;
                }
                pairs.push((coefficients, solution.intercept, solution.iterations));
            }
        }

        let support_indices: Vec<usize> = (0..dataset.n_samples())
            .filter(|&row| is_support[row])
            .collect();
        let mut dual_coefficients = Array2::zeros((pairs.len(), support_indices.len()));
        let mut intercepts = Array1::zeros(pairs.len());
        let mut iterations = Vec::with_capacity(pairs.len());
        for (pair, (coefficients, intercept, count)) in pairs.into_iter().enumerate() {
            for (row, coefficient) in coefficients {
                if let Ok(column) = support_indices.binary_search(&row) {
                    dual_coefficients[[pair, column]] = coefficient;
                }
            }
            intercepts[pair] = intercept;
            iterations.push(count);
        }

        Ok(FittedSupportVectorClassifier {
            support_vectors: records.select(Axis(0), &support_indices),
            support_indices,
            dual_coefficients,
            intercepts,
            classes,
            kernel,
            iterations,
        })
    }
}

impl<Label> Fit<&Dataset<Label>, ()> for SupportVectorClassifier
where
    Label: Clone + Ord,
{
    type Fitted = FittedSupportVectorClassifier<Label>;

    fn fit(&self, dataset: &Dataset<Label>, (): ()) -> Result<Self::Fitted> {
        Self::fit(self, dataset)
    }
}

impl<Label> FitWeighted<&Dataset<Label>, ()> for SupportVectorClassifier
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

/// The support vectors and coefficients learned by
/// [`SupportVectorClassifier`].
///
/// Pairs of classes are ordered `(0, 1), (0, 2), …, (1, 2), …` by position in
/// [`Self::classes`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FittedSupportVectorClassifier<Label> {
    support_vectors: Array2<f64>,
    support_indices: Vec<usize>,
    dual_coefficients: Array2<f64>,
    intercepts: Array1<f64>,
    classes: Vec<Label>,
    kernel: Kernel,
    iterations: Vec<usize>,
}

impl<Label> FittedSupportVectorClassifier<Label> {
    /// Returns the classes in sorted order.
    #[must_use]
    pub fn classes(&self) -> &[Label] {
        &self.classes
    }

    /// Returns the training rows that the model keeps, one per row.
    #[must_use]
    pub const fn support_vectors(&self) -> &Array2<f64> {
        &self.support_vectors
    }

    /// Returns the positions of the support vectors in the training data.
    #[must_use]
    pub fn support_indices(&self) -> &[usize] {
        &self.support_indices
    }

    /// Returns one row per pair of classes and one column per support vector.
    /// A positive coefficient favors the second class of the pair.
    #[must_use]
    pub const fn dual_coefficients(&self) -> &Array2<f64> {
        &self.dual_coefficients
    }

    /// Returns one intercept per pair of classes.
    #[must_use]
    pub const fn intercepts(&self) -> &Array1<f64> {
        &self.intercepts
    }

    /// Returns the kernel, with `gamma` rules replaced by their values.
    #[must_use]
    pub const fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// Returns the solver iterations used for each pair of classes.
    #[must_use]
    pub fn iterations(&self) -> &[usize] {
        &self.iterations
    }

    /// Returns the number of input features seen during fitting.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.support_vectors.ncols()
    }

    /// Computes one score per sample and pair of classes. A positive score
    /// favors the second class of the pair, so with two classes it favors
    /// `classes()[1]`.
    ///
    /// # Errors
    ///
    /// Returns an error when features are empty, non-finite, have the wrong
    /// column count, or produce a non-finite score.
    pub fn decision_function(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        validate_features(records)?;
        validate_feature_count(records.ncols(), self.n_features())?;
        let mut scores = Array2::zeros((records.nrows(), self.intercepts.len()));
        for (row, record) in records.rows().into_iter().enumerate() {
            let similarities = Array1::from_iter(
                self.support_vectors
                    .rows()
                    .into_iter()
                    .map(|support| self.kernel.evaluate(record, support)),
            );
            let values = self.dual_coefficients.dot(&similarities) + &self.intercepts;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(MlError::NonFinitePrediction { index: row });
            }
            scores.row_mut(row).assign(&values);
        }
        Ok(scores)
    }
}

impl<Label: Clone> FittedSupportVectorClassifier<Label> {
    /// Predicts the class that wins the most pairs.
    ///
    /// Ties are resolved in favor of the first sorted class.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::decision_function`].
    pub fn predict(&self, records: ArrayView2<'_, f64>) -> Result<Array1<Label>> {
        let scores = self.decision_function(records)?;
        Ok(Array1::from_iter(scores.rows().into_iter().map(|row| {
            let mut votes = vec![0_usize; self.classes.len()];
            let mut pair = 0;
            for first in 0..self.classes.len() {
                for second in first + 1..self.classes.len() {
                    votes[if row[pair] > 0.0 { second } else { first }] += 1;
                    pair += 1;
                }
            }
            let mut best = 0;
            for class in 1..votes.len() {
                if votes[class] > votes[best] {
                    best = class;
                }
            }
            self.classes[best].clone()
        })))
    }
}

impl<'a, Label: Clone> Predict<ArrayView2<'a, f64>> for FittedSupportVectorClassifier<Label> {
    type Output = Array1<Label>;

    fn predict(&self, records: ArrayView2<'a, f64>) -> Result<Self::Output> {
        Self::predict(self, records)
    }
}

pub(crate) fn validate_c(c: f64) -> Result<()> {
    if c.is_finite() && c > 0.0 {
        Ok(())
    } else {
        Err(MlError::InvalidPenalty(c))
    }
}

pub(crate) fn validate_tolerance(tolerance: f64) -> Result<()> {
    if tolerance.is_finite() && tolerance > 0.0 {
        Ok(())
    } else {
        Err(MlError::InvalidTolerance(tolerance))
    }
}

pub(crate) fn validate_max_iterations(max_iterations: usize) -> Result<()> {
    if max_iterations > 0 {
        Ok(())
    } else {
        Err(MlError::InvalidMaxIterations(max_iterations))
    }
}
