use super::Fold;
use machlearn_core::core::{MlError, Result};

/// Configures cross-validation folds for rows in time order.
///
/// Every fold trains only on rows that come before its test rows, so a model is
/// never scored on the past after learning from the future. The test rows are
/// consecutive blocks at the end of the data, and each fold trains on
/// everything before its block:
///
/// ```text
/// fold 1: train train test  -     -
/// fold 2: train train train test  -
/// fold 3: train train train train test
/// ```
///
/// The rows must already be sorted from oldest to newest. Unlike in the other
/// splitters, the earliest rows are never tested, and each fold leaves out the
/// rows after its test block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeSeriesSplit {
    n_splits: usize,
    max_train_size: Option<usize>,
    test_size: Option<usize>,
    gap: usize,
}

impl TimeSeriesSplit {
    /// Creates a configuration with a growing training window, equal test
    /// sizes, and no gap.
    ///
    /// # Errors
    ///
    /// Returns an error when `n_splits` is less than two.
    pub const fn new(n_splits: usize) -> Result<Self> {
        if n_splits < 2 {
            return Err(MlError::InvalidFoldCount { n_splits });
        }
        Ok(Self {
            n_splits,
            max_train_size: None,
            test_size: None,
            gap: 0,
        })
    }

    /// Limits training to the most recent `max_train_size` rows, which turns
    /// the growing window into a sliding one. `None` removes the limit.
    ///
    /// # Errors
    ///
    /// Returns an error when the size is zero.
    pub const fn with_max_train_size(mut self, max_train_size: Option<usize>) -> Result<Self> {
        if let Some(0) = max_train_size {
            return Err(MlError::InvalidFoldSize(0));
        }
        self.max_train_size = max_train_size;
        Ok(self)
    }

    /// Sets the number of test rows in every fold. `None` divides the row
    /// count by one more than the number of folds, rounding down.
    ///
    /// # Errors
    ///
    /// Returns an error when the size is zero.
    pub const fn with_test_size(mut self, test_size: Option<usize>) -> Result<Self> {
        if let Some(0) = test_size {
            return Err(MlError::InvalidFoldSize(0));
        }
        self.test_size = test_size;
        Ok(self)
    }

    /// Leaves out this many rows between the training and test rows of every
    /// fold. Use it when a row's target is only known some time later.
    #[must_use]
    pub const fn with_gap(mut self, gap: usize) -> Self {
        self.gap = gap;
        self
    }

    /// Returns the number of folds.
    #[must_use]
    pub const fn n_splits(self) -> usize {
        self.n_splits
    }

    /// Returns the largest number of training rows, if limited.
    #[must_use]
    pub const fn max_train_size(self) -> Option<usize> {
        self.max_train_size
    }

    /// Returns the configured number of test rows, if fixed.
    #[must_use]
    pub const fn test_size(self) -> Option<usize> {
        self.test_size
    }

    /// Returns the number of rows left out before the test rows.
    #[must_use]
    pub const fn gap(self) -> usize {
        self.gap
    }

    /// Builds the training and test indices of every fold, earliest first.
    ///
    /// # Errors
    ///
    /// Returns an error when `n_samples` leaves no training row for the first
    /// fold.
    pub fn split(self, n_samples: usize) -> Result<Vec<Fold>> {
        let test_size = self
            .test_size
            .unwrap_or(n_samples / (self.n_splits + 1))
            .max(1);
        let tested = test_size.saturating_mul(self.n_splits);
        let required = tested.saturating_add(self.gap).saturating_add(1);
        if n_samples < required {
            return Err(MlError::InsufficientSamples {
                required,
                actual: n_samples,
            });
        }

        Ok((0..self.n_splits)
            .map(|fold_index| {
                let test_start = n_samples - tested + fold_index * test_size;
                let train_end = test_start - self.gap;
                let train_start = self
                    .max_train_size
                    .map_or(0, |size| train_end.saturating_sub(size));
                Fold::from_ranges(
                    n_samples,
                    train_start..train_end,
                    test_start..test_start + test_size,
                )
            })
            .collect())
    }
}
