// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use super::{
    Gamma, Kernel,
    classifier::{
        DEFAULT_MAX_ITERATIONS, DEFAULT_TOLERANCE, validate_c, validate_max_iterations,
        validate_tolerance,
    },
    solver::{Problem, solve},
};
use machlearn_core::core::{
    Dataset, Fit, FitWeighted, MlError, Predict, Result, validate_feature_count, validate_features,
    validate_sample_weights,
};

/// Configures epsilon-support vector regression.
///
/// Errors smaller than `epsilon` cost nothing, and larger ones cost `C` per
/// unit. Scale the features first.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SupportVectorRegressor {
    c: f64,
    epsilon: f64,
    kernel: Kernel,
    tolerance: f64,
    max_iterations: usize,
}

impl Default for SupportVectorRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl SupportVectorRegressor {
    /// Creates a regressor with `C = 1`, `epsilon = 0.1`, and an RBF kernel.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            c: 1.0,
            epsilon: 0.1,
            kernel: Kernel::Rbf {
                gamma: Gamma::Scale,
            },
            tolerance: DEFAULT_TOLERANCE,
            max_iterations: DEFAULT_MAX_ITERATIONS,
        }
    }

    /// Sets the penalty `C` on errors beyond `epsilon`.
    ///
    /// # Errors
    ///
    /// Returns an error when `c` is non-positive, NaN, or infinite.
    pub fn with_c(mut self, c: f64) -> Result<Self> {
        validate_c(c)?;
        self.c = c;
        Ok(self)
    }

    /// Sets the half-width of the band in which errors are ignored.
    ///
    /// # Errors
    ///
    /// Returns an error when `epsilon` is negative, NaN, or infinite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self> {
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(MlError::InvalidEpsilon(epsilon));
        }
        self.epsilon = epsilon;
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

    /// Sets the solver's iteration budget.
    ///
    /// # Errors
    ///
    /// Returns an error when `max_iterations` is zero.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Result<Self> {
        validate_max_iterations(max_iterations)?;
        self.max_iterations = max_iterations;
        Ok(self)
    }

    /// Fits the model.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid kernel parameters, a non-finite kernel
    /// value, or failure to converge within the iteration budget.
    pub fn fit(&self, dataset: &Dataset<f64>) -> Result<FittedSupportVectorRegressor> {
        self.fit_rows(dataset, Array1::ones(dataset.n_samples()).view())
    }

    /// Fits like [`Self::fit`], but scales each row's penalty by its entry in
    /// `weights`. Rows with a weight of zero are ignored.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::fit`], and an error when the weight
    /// count differs from the row count, a weight is negative or non-finite,
    /// or the weights do not have a positive, finite sum.
    pub fn fit_weighted(
        &self,
        dataset: &Dataset<f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<FittedSupportVectorRegressor> {
        validate_sample_weights(weights, dataset.n_samples())?;
        self.fit_rows(dataset, weights)
    }

    fn fit_rows(
        &self,
        dataset: &Dataset<f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<FittedSupportVectorRegressor> {
        let records = dataset.records();
        let targets = dataset.targets();
        if let Some(index) = targets.iter().position(|target| !target.is_finite()) {
            return Err(MlError::NonFiniteActualTarget { index });
        }
        let kept: Vec<usize> = (0..dataset.n_samples())
            .filter(|&row| weights[row] > 0.0)
            .collect();
        let count = kept.len();
        let kernel = self.kernel.resolve(records, &kept)?;

        // The first `count` variables push the prediction up, the others down.
        let sign = |index: usize| if index < count { 1.0 } else { -1.0 };
        let problem = Problem {
            records,
            rows: &kept,
            kernel,
            signs: (0..2 * count).map(sign).collect(),
            linear: (0..2 * count)
                .map(|index| self.epsilon - sign(index) * targets[kept[index % count]])
                .collect(),
            upper: (0..2 * count)
                .map(|index| self.c * weights[kept[index % count]])
                .collect(),
        };
        let solution = solve(problem, self.tolerance, self.max_iterations)?;

        let mut support_indices = Vec::new();
        let mut dual_coefficients = Vec::new();
        for (position, &row) in kept.iter().enumerate() {
            let coefficient = solution.alphas[position] - solution.alphas[position + count];
            if coefficient != 0.0 {
                support_indices.push(row);
                dual_coefficients.push(coefficient);
            }
        }

        Ok(FittedSupportVectorRegressor {
            support_vectors: records.select(Axis(0), &support_indices),
            support_indices,
            dual_coefficients: Array1::from_vec(dual_coefficients),
            intercept: solution.intercept,
            kernel,
            iterations: solution.iterations,
        })
    }
}

impl Fit<&Dataset<f64>, ()> for SupportVectorRegressor {
    type Fitted = FittedSupportVectorRegressor;

    fn fit(&self, dataset: &Dataset<f64>, (): ()) -> Result<Self::Fitted> {
        Self::fit(self, dataset)
    }
}

impl FitWeighted<&Dataset<f64>, ()> for SupportVectorRegressor {
    fn fit_weighted(
        &self,
        dataset: &Dataset<f64>,
        (): (),
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self::Fitted> {
        Self::fit_weighted(self, dataset, weights)
    }
}

/// The support vectors and coefficients learned by
/// [`SupportVectorRegressor`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FittedSupportVectorRegressor {
    support_vectors: Array2<f64>,
    support_indices: Vec<usize>,
    dual_coefficients: Array1<f64>,
    intercept: f64,
    kernel: Kernel,
    iterations: usize,
}

impl FittedSupportVectorRegressor {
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

    /// Returns one coefficient per support vector.
    #[must_use]
    pub const fn dual_coefficients(&self) -> &Array1<f64> {
        &self.dual_coefficients
    }

    /// Returns the fitted intercept.
    #[must_use]
    pub const fn intercept(&self) -> f64 {
        self.intercept
    }

    /// Returns the kernel, with `gamma` rules replaced by their values.
    #[must_use]
    pub const fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// Returns the solver iterations used.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the number of input features seen during fitting.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.support_vectors.ncols()
    }

    /// Predicts a value for every row.
    ///
    /// # Errors
    ///
    /// Returns an error when features are empty, non-finite, have the wrong
    /// column count, or produce a non-finite prediction.
    pub fn predict(&self, records: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        validate_features(records)?;
        validate_feature_count(records.ncols(), self.n_features())?;
        records
            .rows()
            .into_iter()
            .enumerate()
            .map(|(index, record)| {
                let value = self
                    .support_vectors
                    .rows()
                    .into_iter()
                    .zip(&self.dual_coefficients)
                    .map(|(support, coefficient)| {
                        coefficient * self.kernel.evaluate(record, support)
                    })
                    .sum::<f64>()
                    + self.intercept;
                if value.is_finite() {
                    Ok(value)
                } else {
                    Err(MlError::NonFinitePrediction { index })
                }
            })
            .collect()
    }
}

impl<'a> Predict<ArrayView2<'a, f64>> for FittedSupportVectorRegressor {
    type Output = Array1<f64>;

    fn predict(&self, records: ArrayView2<'a, f64>) -> Result<Self::Output> {
        Self::predict(self, records)
    }
}
