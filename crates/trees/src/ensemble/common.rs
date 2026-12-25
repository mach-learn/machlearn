// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use ndarray::{Array1, ArrayView2};
use rand::{RngExt, SeedableRng, seq::index};
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::tree::{Criterion, GrowthLimits, Node, build_tree};
use machlearn_core::core::{MlError, Result};

/// Controls how many features are considered at each split of each tree in a
/// random forest.
///
/// A fresh random subset of this size is drawn independently at every split,
/// not once per tree, matching standard random-forest practice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MaxFeatures {
    /// Every feature is a candidate at every split.
    All,
    /// `floor(sqrt(n_features))` features, at least one.
    Sqrt,
    /// `floor(log2(n_features))` features, at least one.
    Log2,
    /// A fixed number of features, clamped to the available feature count.
    Fixed(usize),
}

pub(super) fn validate_max_features(max_features: MaxFeatures) -> Result<()> {
    if matches!(max_features, MaxFeatures::Fixed(0)) {
        return Err(MlError::InvalidMaxFeatures(0));
    }
    Ok(())
}

pub(super) fn validate_n_estimators(n_estimators: usize) -> Result<()> {
    if n_estimators == 0 {
        return Err(MlError::InvalidEstimatorCount(n_estimators));
    }
    Ok(())
}

/// Resolves [`MaxFeatures`] to a concrete count, clamped to `[1, n_features]`.
pub(super) fn max_features_count(max_features: MaxFeatures, n_features: usize) -> usize {
    let requested = match max_features {
        MaxFeatures::All => n_features,
        MaxFeatures::Sqrt => {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation
            )]
            let count = (n_features as f64).sqrt().floor() as usize;
            count
        }
        MaxFeatures::Log2 => {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation
            )]
            let count = (n_features as f64).log2().floor() as usize;
            count
        }
        MaxFeatures::Fixed(count) => count,
    };
    requested.clamp(1, n_features)
}

/// Scales positive weights so they average one.
pub(super) fn with_unit_mean(weights: Array1<f64>) -> Array1<f64> {
    #[allow(clippy::cast_precision_loss)]
    let scale = weights.len() as f64 / weights.sum();
    weights * scale
}

/// Everything the trees of one random forest share.
pub(super) struct ForestPlan<'a, C> {
    pub(super) records: ArrayView2<'a, f64>,
    /// Relative probability of drawing each row for a bootstrap sample.
    pub(super) weights: &'a Array1<f64>,
    pub(super) limits: GrowthLimits,
    /// Number of candidate features drawn at each split.
    pub(super) feature_count: usize,
    pub(super) seed: u64,
    pub(super) criterion: C,
}

impl<C> ForestPlan<'_, C>
where
    C: Criterion + Sync,
    C::Leaf: Send,
{
    /// Grows `n_estimators` trees in tree order, on Rayon's current thread
    /// pool when the `parallel` feature is enabled.
    ///
    /// The forest is identical with or without the feature and for any number
    /// of threads, because no tree depends on another's random draws.
    pub(super) fn grow(&self, n_estimators: usize) -> Vec<Node<C::Leaf>> {
        #[cfg(feature = "parallel")]
        let tree_indices = (0..n_estimators).into_par_iter();
        #[cfg(not(feature = "parallel"))]
        let tree_indices = 0..n_estimators;

        tree_indices.map(|index| self.grow_tree(index)).collect()
    }

    /// Grows one tree on its own bootstrap sample, drawing from the random
    /// stream numbered `tree_index` of the forest's seed.
    fn grow_tree(&self, tree_index: usize) -> Node<C::Leaf> {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        rng.set_stream(tree_index as u64);

        let bootstrap_rows = draw_rows(self.weights, &mut rng);
        let mut feature_sampler = |available: usize| {
            index::sample(&mut rng, available, self.feature_count.min(available)).into_vec()
        };
        build_tree(
            self.records,
            bootstrap_rows,
            0,
            &self.limits,
            &self.criterion,
            &mut feature_sampler,
        )
    }
}

/// Draws as many rows as there are, with replacement, each with probability
/// proportional to its positive weight.
#[allow(clippy::float_cmp)]
fn draw_rows(weights: &Array1<f64>, rng: &mut ChaCha8Rng) -> Vec<usize> {
    let n_samples = weights.len();
    if weights.iter().all(|&weight| weight == weights[0]) {
        return (0..n_samples)
            .map(|_| rng.random_range(0..n_samples))
            .collect();
    }

    let mut total = 0.0;
    let cumulative: Vec<f64> = weights
        .iter()
        .map(|weight| {
            total += weight;
            total
        })
        .collect();
    (0..n_samples)
        .map(|_| {
            let position = rng.random::<f64>() * total;
            // Rounding can place a position at the very end of the range.
            cumulative
                .partition_point(|&end| end <= position)
                .min(n_samples - 1)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::*;
    use crate::tree::VarianceCriterion;

    #[test]
    fn rows_are_drawn_in_proportion_to_their_weight() {
        let weights = Array1::from_shape_fn(10_000, |row| if row % 2 == 0 { 3.0 } else { 1.0 });
        let mut rng = ChaCha8Rng::seed_from_u64(5);

        let rows = draw_rows(&weights, &mut rng);

        assert_eq!(rows.len(), 10_000);
        let heavy = rows.iter().filter(|&&row| row % 2 == 0).count();
        // Expect 7500, with a standard deviation of about 43.
        assert!((7_250..=7_750).contains(&heavy), "{heavy}");
    }

    #[test]
    fn forest_matches_trees_grown_one_at_a_time() {
        let records = Array2::from_shape_fn((60, 4), |(row, column)| {
            f64::from(u32::try_from((row * (7 + 4 * column) + column) % 31).unwrap())
        });
        let targets = Array1::from_shape_fn(60, |row| records[[row, 0]] * records[[row, 1]]);
        let weights = Array1::from_shape_fn(60, |row| 1.0 + records[[row, 2]]);
        let row_weights = Array1::ones(60);
        let plan = ForestPlan {
            records: records.view(),
            weights: &weights,
            limits: GrowthLimits {
                max_depth: None,
                min_samples_split: 2,
                min_samples_leaf: 1,
            },
            feature_count: 2,
            seed: 11,
            criterion: VarianceCriterion {
                targets: &targets,
                weights: row_weights.view(),
            },
        };

        let forest = plan.grow(12);

        let one_at_a_time: Vec<_> = (0..12).map(|index| plan.grow_tree(index)).collect();
        assert_eq!(forest, one_at_a_time);
        // Trees use different random streams, so they must not be copies.
        assert!(forest.windows(2).all(|pair| pair[0] != pair[1]));
    }
}
