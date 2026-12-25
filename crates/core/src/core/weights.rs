// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use std::borrow::Cow;

use ndarray::{Array1, ArrayView1, Axis};

use crate::core::{Dataset, MlError, Result};

/// Controls how much each class counts while a classifier is trained.
///
/// For arbitrary per-class weights, build sample weights with
/// [`sample_weights_by_class`] and pass them to an estimator's
/// `fit_weighted`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ClassWeight {
    /// Every row keeps its own weight, so frequent classes count for more.
    #[default]
    Uniform,
    /// Rows are reweighted so every class has the same total weight, while
    /// the weight summed over all rows stays the same.
    ///
    /// A class's rows are scaled by `total / (n_classes * class_total)`,
    /// where totals are sums of sample weights. Without sample weights, this
    /// is scikit-learn's `class_weight="balanced"`. With them, scikit-learn's
    /// tree-based classifiers still count rows instead.
    Balanced,
}

impl ClassWeight {
    /// Multiplies `weights`, which must all be positive, by each row's class
    /// weight.
    #[must_use]
    pub fn apply<Label: Ord>(
        self,
        targets: ArrayView1<'_, Label>,
        mut weights: Array1<f64>,
    ) -> Array1<f64> {
        if self == Self::Uniform {
            return weights;
        }

        let mut classes: Vec<&Label> = targets.iter().collect();
        classes.sort_unstable();
        classes.dedup();
        let class_indices: Vec<usize> = targets
            .iter()
            .map(|label| classes.binary_search(&label).unwrap_or(0))
            .collect();
        let mut class_totals = vec![0.0_f64; classes.len()];
        for (&class_index, &weight) in class_indices.iter().zip(&weights) {
            class_totals[class_index] += weight;
        }

        #[allow(clippy::cast_precision_loss)]
        let target_total = weights.sum() / classes.len() as f64;
        for (weight, &class_index) in weights.iter_mut().zip(&class_indices) {
            *weight *= target_total / class_totals[class_index];
        }
        weights
    }
}

/// Builds one sample weight per target from a weight for each class.
///
/// ```
/// use machlearn_core::core::sample_weights_by_class;
/// use ndarray::array;
///
/// let targets = array!["ok", "fraud", "ok"];
/// let weights = sample_weights_by_class(targets.view(), |&label| {
///     if label == "fraud" { 10.0 } else { 1.0 }
/// });
/// assert_eq!(weights, array![1.0, 10.0, 1.0]);
/// ```
#[must_use]
pub fn sample_weights_by_class<Label>(
    targets: ArrayView1<'_, Label>,
    class_weight: impl FnMut(&Label) -> f64,
) -> Array1<f64> {
    Array1::from_iter(targets.iter().map(class_weight))
}

/// Checks that `weights` holds one usable weight for each of `n_samples` rows.
///
/// # Errors
///
/// Returns an error when the weight count differs from the row count, a
/// weight is negative or non-finite, or the weights do not have a positive,
/// finite sum.
pub fn validate_sample_weights(weights: ArrayView1<'_, f64>, n_samples: usize) -> Result<()> {
    if weights.len() != n_samples {
        return Err(MlError::MismatchedSampleWeightCount {
            expected: n_samples,
            actual: weights.len(),
        });
    }
    if let Some((index, &value)) = weights
        .iter()
        .enumerate()
        .find(|(_index, weight)| !weight.is_finite() || **weight < 0.0)
    {
        return Err(MlError::InvalidSampleWeight { index, value });
    }
    let total = weights.sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(MlError::InvalidTotalSampleWeight(total));
    }
    Ok(())
}

/// Validates sample weights and drops the rows whose weight is zero, so an
/// estimator only ever sees positive weights.
///
/// Row indices in later errors count the remaining rows.
///
/// # Errors
///
/// Returns an error when the weight count differs from the row count, a
/// weight is negative or non-finite, or the weights do not have a positive,
/// finite sum.
pub fn weighted_rows<'a, Target: Clone>(
    dataset: &'a Dataset<Target>,
    weights: ArrayView1<'_, f64>,
) -> Result<(Cow<'a, Dataset<Target>>, Array1<f64>)> {
    validate_sample_weights(weights, dataset.n_samples())?;

    let kept: Vec<usize> = weights
        .iter()
        .enumerate()
        .filter(|(_index, weight)| **weight > 0.0)
        .map(|(index, _weight)| index)
        .collect();
    if kept.len() == weights.len() {
        return Ok((Cow::Borrowed(dataset), weights.to_owned()));
    }
    let remaining = Dataset::new(
        dataset.records().select(Axis(0), &kept),
        dataset.targets().select(Axis(0), &kept),
    )?;
    Ok((Cow::Owned(remaining), weights.select(Axis(0), &kept)))
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use ndarray::array;

    use super::{ClassWeight, weighted_rows};
    use crate::core::{Dataset, MlError};

    #[test]
    fn balancing_equalizes_class_totals_and_keeps_the_overall_total() {
        let targets = array!["a", "b", "a", "a"];

        let balanced = ClassWeight::Balanced.apply(targets.view(), array![1.0, 1.0, 2.0, 1.0]);

        assert_eq!(balanced, array![0.625, 2.5, 1.25, 0.625]);
        let uniform = ClassWeight::Uniform.apply(targets.view(), array![1.0, 1.0, 2.0, 1.0]);
        assert_eq!(uniform, array![1.0, 1.0, 2.0, 1.0]);
    }

    #[test]
    fn rows_without_weight_are_dropped() {
        let dataset = Dataset::new(array![[1.0], [2.0], [3.0]], array![1, 2, 3]).unwrap();

        let (kept, weights) = weighted_rows(&dataset, array![0.5, 0.0, 2.0].view()).unwrap();
        assert_eq!(kept.records(), array![[1.0], [3.0]]);
        assert_eq!(kept.targets(), array![1, 3]);
        assert_eq!(weights, array![0.5, 2.0]);

        let (all, _weights) = weighted_rows(&dataset, array![0.5, 1.0, 2.0].view()).unwrap();
        assert!(matches!(all, Cow::Borrowed(_)));
    }

    #[test]
    fn rejects_unusable_weights() {
        let dataset = Dataset::new(array![[1.0], [2.0]], array![1, 2]).unwrap();
        let error =
            |weights: ndarray::Array1<f64>| weighted_rows(&dataset, weights.view()).unwrap_err();

        assert_eq!(
            error(array![1.0]),
            MlError::MismatchedSampleWeightCount {
                expected: 2,
                actual: 1,
            }
        );
        assert_eq!(
            error(array![1.0, -1.0]),
            MlError::InvalidSampleWeight {
                index: 1,
                value: -1.0,
            }
        );
        assert!(matches!(
            error(array![f64::NAN, 1.0]),
            MlError::InvalidSampleWeight { index: 0, .. }
        ));
        assert_eq!(
            error(array![0.0, 0.0]),
            MlError::InvalidTotalSampleWeight(0.0)
        );
        assert_eq!(
            error(array![f64::MAX, f64::MAX]),
            MlError::InvalidTotalSampleWeight(f64::INFINITY)
        );
    }
}
