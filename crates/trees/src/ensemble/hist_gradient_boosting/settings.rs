//! Options shared by both histogram gradient-boosting estimators.

use machlearn_core::core::{MlError, Result};

/// Ends boosting once the loss on held-out rows stops improving.
///
/// A fraction of the training rows is set aside before fitting; they are not
/// used to grow trees. Boosting stops after an iteration when none of the last
/// `patience` validation losses is more than `tolerance` below the loss before
/// them. The trees of those last iterations are kept.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EarlyStopping {
    validation_fraction: f64,
    patience: usize,
    tolerance: f64,
}

impl Default for EarlyStopping {
    fn default() -> Self {
        Self::new()
    }
}

impl EarlyStopping {
    /// Holds out a tenth of the rows and waits ten iterations for an
    /// improvement above `1e-7`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            validation_fraction: 0.1,
            patience: 10,
            tolerance: 1e-7,
        }
    }

    /// Sets the fraction of rows held out for validation.
    ///
    /// # Errors
    ///
    /// Returns an error unless `fraction` is strictly between zero and one.
    pub fn with_validation_fraction(mut self, fraction: f64) -> Result<Self> {
        if !(fraction > 0.0 && fraction < 1.0) {
            return Err(MlError::InvalidValidationFraction(fraction));
        }
        self.validation_fraction = fraction;
        Ok(self)
    }

    /// Sets how many iterations may pass without an improvement.
    ///
    /// # Errors
    ///
    /// Returns an error when `patience` is zero.
    pub fn with_patience(mut self, patience: usize) -> Result<Self> {
        if patience == 0 {
            return Err(MlError::InvalidPatience(patience));
        }
        self.patience = patience;
        Ok(self)
    }

    /// Sets how much the loss must drop to count as an improvement.
    ///
    /// # Errors
    ///
    /// Returns an error when `tolerance` is non-positive, NaN, or infinite.
    pub fn with_tolerance(mut self, tolerance: f64) -> Result<Self> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(MlError::InvalidTolerance(tolerance));
        }
        self.tolerance = tolerance;
        Ok(self)
    }

    /// Returns the fraction of rows held out for validation.
    #[must_use]
    pub const fn validation_fraction(self) -> f64 {
        self.validation_fraction
    }

    /// Returns how many iterations may pass without an improvement.
    #[must_use]
    pub const fn patience(self) -> usize {
        self.patience
    }

    /// Returns how much the loss must drop to count as an improvement.
    #[must_use]
    pub const fn tolerance(self) -> f64 {
        self.tolerance
    }

    /// Whether boosting should end, given the validation losses so far.
    pub(super) fn should_stop(self, losses: &[f64]) -> bool {
        losses.len() > self.patience && {
            let (earlier, recent) = losses.split_at(losses.len() - self.patience);
            let target = earlier[earlier.len() - 1] - self.tolerance;
            recent.iter().all(|&loss| loss >= target)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Settings {
    pub(super) max_iterations: usize,
    pub(super) learning_rate: f64,
    pub(super) max_leaf_nodes: usize,
    pub(super) max_depth: Option<usize>,
    pub(super) min_samples_leaf: usize,
    pub(super) l2_regularization: f64,
    pub(super) max_bins: usize,
    pub(super) early_stopping: Option<EarlyStopping>,
    pub(super) seed: u64,
}

impl Settings {
    pub(super) const DEFAULT: Self = Self {
        max_iterations: 100,
        learning_rate: 0.1,
        max_leaf_nodes: 31,
        max_depth: None,
        min_samples_leaf: 20,
        l2_regularization: 0.0,
        max_bins: 255,
        early_stopping: None,
        seed: 0,
    };
}

/// Adds the builder methods and getters for [`Settings`] to an estimator.
macro_rules! shared_options {
    ($estimator:ident) => {
        impl $estimator {
            /// Sets the largest number of boosting iterations. The default
            /// is 100.
            ///
            /// # Errors
            ///
            /// Returns an error when `max_iterations` is zero.
            pub fn with_max_iterations(mut self, max_iterations: usize) -> Result<Self> {
                if max_iterations == 0 {
                    return Err(MlError::InvalidMaxIterations(max_iterations));
                }
                self.settings.max_iterations = max_iterations;
                Ok(self)
            }

            /// Sets the shrinkage applied to every tree. The default is `0.1`.
            ///
            /// # Errors
            ///
            /// Returns an error when `learning_rate` is non-positive, NaN, or
            /// infinite.
            pub fn with_learning_rate(mut self, learning_rate: f64) -> Result<Self> {
                if !learning_rate.is_finite() || learning_rate <= 0.0 {
                    return Err(MlError::InvalidLearningRate(learning_rate));
                }
                self.settings.learning_rate = learning_rate;
                Ok(self)
            }

            /// Sets the largest number of leaves a tree may have. The default
            /// is 31.
            ///
            /// # Errors
            ///
            /// Returns an error when `max_leaf_nodes` is less than two.
            pub fn with_max_leaf_nodes(mut self, max_leaf_nodes: usize) -> Result<Self> {
                if max_leaf_nodes < 2 {
                    return Err(MlError::InvalidMaxLeafNodes(max_leaf_nodes));
                }
                self.settings.max_leaf_nodes = max_leaf_nodes;
                Ok(self)
            }

            /// Limits how many splits lie between the root and any leaf. There
            /// is no limit by default.
            #[must_use]
            pub const fn with_max_depth(mut self, max_depth: Option<usize>) -> Self {
                self.settings.max_depth = max_depth;
                self
            }

            /// Sets the minimum number of rows in every leaf. The default is
            /// 20, so a training set of fewer than 40 rows yields a constant
            /// model unless this is lowered.
            ///
            /// # Errors
            ///
            /// Returns an error when `min_samples_leaf` is zero.
            pub fn with_min_samples_leaf(mut self, min_samples_leaf: usize) -> Result<Self> {
                if min_samples_leaf == 0 {
                    return Err(MlError::InvalidMinSamplesLeaf(min_samples_leaf));
                }
                self.settings.min_samples_leaf = min_samples_leaf;
                Ok(self)
            }

            /// Sets the L2 penalty on leaf values. The default is zero.
            ///
            /// # Errors
            ///
            /// Returns an error when the penalty is negative, NaN, or infinite.
            pub fn with_l2_regularization(mut self, l2_regularization: f64) -> Result<Self> {
                if !l2_regularization.is_finite() || l2_regularization < 0.0 {
                    return Err(MlError::InvalidRegularization(l2_regularization));
                }
                self.settings.l2_regularization = l2_regularization;
                Ok(self)
            }

            /// Sets the largest number of bins for a feature's observed
            /// values; missing values have a bin of their own. The default is
            /// 255.
            ///
            /// # Errors
            ///
            /// Returns an error unless `max_bins` is between 2 and 255.
            pub fn with_max_bins(mut self, max_bins: usize) -> Result<Self> {
                if !(2..=255).contains(&max_bins) {
                    return Err(MlError::InvalidMaxBins(max_bins));
                }
                self.settings.max_bins = max_bins;
                Ok(self)
            }

            /// Turns early stopping on or off. It is off by default.
            #[must_use]
            pub const fn with_early_stopping(
                mut self,
                early_stopping: Option<EarlyStopping>,
            ) -> Self {
                self.settings.early_stopping = early_stopping;
                self
            }

            /// Sets the seed that picks the early-stopping validation rows.
            #[must_use]
            pub const fn with_seed(mut self, seed: u64) -> Self {
                self.settings.seed = seed;
                self
            }

            /// Returns the largest number of boosting iterations.
            #[must_use]
            pub const fn max_iterations(self) -> usize {
                self.settings.max_iterations
            }

            /// Returns the configured learning rate.
            #[must_use]
            pub const fn learning_rate(self) -> f64 {
                self.settings.learning_rate
            }

            /// Returns the configured leaf limit.
            #[must_use]
            pub const fn max_leaf_nodes(self) -> usize {
                self.settings.max_leaf_nodes
            }

            /// Returns the configured depth limit.
            #[must_use]
            pub const fn max_depth(self) -> Option<usize> {
                self.settings.max_depth
            }

            /// Returns the configured minimum leaf row count.
            #[must_use]
            pub const fn min_samples_leaf(self) -> usize {
                self.settings.min_samples_leaf
            }

            /// Returns the configured L2 penalty.
            #[must_use]
            pub const fn l2_regularization(self) -> f64 {
                self.settings.l2_regularization
            }

            /// Returns the configured bin limit.
            #[must_use]
            pub const fn max_bins(self) -> usize {
                self.settings.max_bins
            }

            /// Returns the early-stopping rule, if any.
            #[must_use]
            pub const fn early_stopping(self) -> Option<EarlyStopping> {
                self.settings.early_stopping
            }

            /// Returns the validation-split seed.
            #[must_use]
            pub const fn seed(self) -> u64 {
                self.settings.seed
            }
        }
    };
}

pub(super) use shared_options;
