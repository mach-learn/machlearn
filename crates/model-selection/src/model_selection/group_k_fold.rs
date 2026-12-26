use std::{cmp::Reverse, collections::BTreeMap};

use super::Fold;
use machlearn_core::core::{MlError, Result};

/// Configures K-fold cross-validation partitions that keep groups together.
///
/// Use this when several rows belong to the same patient, customer, or device.
/// Every group appears in exactly one test fold, and never in the training and
/// test rows of the same fold, so a model is always scored on groups it has not
/// seen.
///
/// Groups are assigned from largest to smallest, each to the fold with the
/// fewest test rows so far. Fold sizes are therefore close, but not always as
/// equal as the groups would allow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupKFold {
    n_splits: usize,
}

impl GroupKFold {
    /// Creates a group K-fold configuration.
    ///
    /// # Errors
    ///
    /// Returns an error when `n_splits` is less than two.
    pub const fn new(n_splits: usize) -> Result<Self> {
        if n_splits < 2 {
            return Err(MlError::InvalidFoldCount { n_splits });
        }
        Ok(Self { n_splits })
    }

    /// Returns the number of folds.
    #[must_use]
    pub const fn n_splits(self) -> usize {
        self.n_splits
    }

    /// Builds training/test index partitions, given the group of every row.
    ///
    /// The result is deterministic: groups of the same size are assigned in
    /// sorted order. Indices keep their original order within each fold.
    ///
    /// # Errors
    ///
    /// Returns an error when there are fewer distinct groups than folds.
    pub fn split<Group: Ord>(self, groups: &[Group]) -> Result<Vec<Fold>> {
        let mut members: BTreeMap<&Group, Vec<usize>> = BTreeMap::new();
        for (index, group) in groups.iter().enumerate() {
            members.entry(group).or_default().push(index);
        }
        if members.len() < self.n_splits {
            return Err(MlError::InsufficientGroups {
                required: self.n_splits,
                actual: members.len(),
            });
        }

        let mut members: Vec<_> = members.into_values().collect();
        members.sort_by_key(|rows| Reverse(rows.len()));
        let mut test_indices = vec![Vec::new(); self.n_splits];
        for rows in members {
            if let Some(smallest) = test_indices.iter_mut().min_by_key(|fold| fold.len()) {
                smallest.extend(rows);
            }
        }
        Ok(test_indices
            .into_iter()
            .map(|mut indices| {
                indices.sort_unstable();
                Fold::from_test_indices(groups.len(), indices)
            })
            .collect())
    }
}
