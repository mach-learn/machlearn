// ndarray views are lightweight descriptors; accepting them by value avoids
// requiring callers to borrow temporary views.
#![allow(clippy::needless_pass_by_value)]

use std::cmp::Ordering;

use ndarray::{Array1, ArrayView1, ArrayView2};

use machlearn_core::core::{MlError, Result};

/// A binary decision tree over `f64` features, generic over the payload
/// stored at each leaf (class probabilities for a classifier, a mean value
/// for a regressor).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Node<Leaf> {
    Leaf(Leaf),
    Split {
        feature_index: usize,
        threshold: f64,
        /// Training rows that reached this node.
        n_samples: usize,
        /// Node impurity minus the weighted average impurity of the two
        /// children, times the mean weight of the node's rows. Multiplied by
        /// `n_samples`, this is the split's total contribution to
        /// feature-importance reporting.
        impurity_decrease: f64,
        left: Box<Node<Leaf>>,
        right: Box<Node<Leaf>>,
    },
}

impl<Leaf> Node<Leaf> {
    /// Walks the tree for `row`, following the left branch when the split
    /// feature is at most the threshold and the right branch otherwise.
    pub(crate) fn leaf_for(&self, row: ArrayView1<'_, f64>) -> &Leaf {
        match self {
            Self::Leaf(leaf) => leaf,
            Self::Split {
                feature_index,
                threshold,
                left,
                right,
                ..
            } => {
                if row[*feature_index] <= *threshold {
                    left.leaf_for(row)
                } else {
                    right.leaf_for(row)
                }
            }
        }
    }

    fn accumulate_importances(&self, importances: &mut [f64]) {
        if let Self::Split {
            feature_index,
            n_samples,
            impurity_decrease,
            left,
            right,
            ..
        } = self
        {
            #[allow(clippy::cast_precision_loss)]
            let row_count = *n_samples as f64;
            importances[*feature_index] += row_count * impurity_decrease;
            left.accumulate_importances(importances);
            right.accumulate_importances(importances);
        }
    }
}

/// Mean-decrease-in-impurity feature importances for a single tree,
/// normalized to sum to one.
///
/// A tree with no splits (a single leaf) has no informative feature and
/// reports every importance as zero rather than dividing by zero.
pub(crate) fn feature_importances<Leaf>(root: &Node<Leaf>, n_features: usize) -> Array1<f64> {
    let mut importances = vec![0.0_f64; n_features];
    root.accumulate_importances(&mut importances);
    let total: f64 = importances.iter().sum();
    if total > 0.0 {
        for value in &mut importances {
            *value /= total;
        }
    }
    Array1::from_vec(importances)
}

/// Depth and sample-count constraints that stop tree growth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GrowthLimits {
    pub(crate) max_depth: Option<usize>,
    pub(crate) min_samples_split: usize,
    pub(crate) min_samples_leaf: usize,
}

/// Learning objective of a tree: how impure a set of rows is, and what a leaf
/// holding those rows predicts.
///
/// Impurity is computed from statistics that are updated one row at a time,
/// so every threshold of a feature can be scored in a single sweep instead of
/// rescanning the node's rows per threshold.
pub(crate) trait Criterion {
    /// Payload stored at each leaf.
    type Leaf;
    /// Running statistics over a set of rows.
    type Statistics;

    /// Statistics of an empty set of rows.
    fn empty(&self) -> Self::Statistics;

    /// Adds one training row to `statistics`.
    fn add(&self, statistics: &mut Self::Statistics, row: usize);

    /// Total weight of the accumulated rows.
    fn weight(&self, statistics: &Self::Statistics) -> f64;

    /// Impurity of the accumulated rows, which must not be empty.
    fn impurity(&self, statistics: &Self::Statistics) -> f64;

    /// Builds the leaf predicting for `rows`.
    fn leaf(&self, rows: &[usize]) -> Self::Leaf;
}

struct SplitCandidate {
    feature_index: usize,
    threshold: f64,
    /// Sample-size-weighted average impurity of the two children, i.e. the
    /// score this split was chosen to minimize.
    weighted_impurity: f64,
    left_rows: Vec<usize>,
    right_rows: Vec<usize>,
}

/// Finds the lowest-weighted-impurity binary split among the midpoints
/// between consecutive distinct sorted values of every candidate feature,
/// restricted to splits where both partitions have at least
/// `min_samples_leaf` rows.
///
/// The criterion determines how much each partition's impurity contributes to
/// the split score; `min_samples_leaf` is always a plain row count, unaffected
/// by weighting. Ties are resolved in favor of the first candidate feature
/// and, within a feature, the smallest threshold, making the search
/// deterministic for a given candidate feature order.
///
/// Each feature costs one sort plus two linear sweeps. Right partitions are
/// accumulated from the far end rather than by subtracting the left partition
/// from the node total, which would lose precision when targets differ by many
/// orders of magnitude.
fn best_split<C: Criterion>(
    records: ArrayView2<'_, f64>,
    rows: &[usize],
    candidate_features: &[usize],
    min_samples_leaf: usize,
    total_weight: f64,
    criterion: &C,
) -> Option<SplitCandidate> {
    // Split positions `first..=last` leave enough rows on both sides.
    let first = min_samples_leaf.max(1);
    let last = rows.len().checked_sub(first)?;
    if first > last {
        return None;
    }

    let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(rows.len());
    let mut best_ordered: Vec<(f64, usize)> = Vec::with_capacity(rows.len());
    // Weighted impurity of `ordered[split_at..]`, indexed by `split_at`.
    let mut right_scores = vec![0.0_f64; rows.len()];
    let mut best_score = f64::INFINITY;
    let mut best = None;

    for &feature_index in candidate_features {
        ordered.clear();
        ordered.extend(rows.iter().map(|&row| (records[[row, feature_index]], row)));
        ordered.sort_by(|left, right| left.0.total_cmp(&right.0));

        let is_boundary = |split_at: usize| {
            ordered[split_at - 1].0.total_cmp(&ordered[split_at].0) != Ordering::Equal
        };

        let mut right = criterion.empty();
        for split_at in (first..ordered.len()).rev() {
            criterion.add(&mut right, ordered[split_at].1);
            if split_at <= last && is_boundary(split_at) {
                right_scores[split_at] = criterion.weight(&right) * criterion.impurity(&right);
            }
        }

        let mut left = criterion.empty();
        let mut improved = false;
        for split_at in 1..=last {
            criterion.add(&mut left, ordered[split_at - 1].1);
            if split_at < first || !is_boundary(split_at) {
                continue;
            }

            let left_score = criterion.weight(&left) * criterion.impurity(&left);
            let weighted_impurity = (left_score + right_scores[split_at]) / total_weight;
            if weighted_impurity < best_score {
                best_score = weighted_impurity;
                best = Some((feature_index, split_at));
                improved = true;
            }
        }
        if improved {
            std::mem::swap(&mut ordered, &mut best_ordered);
        }
    }

    best.map(|(feature_index, split_at)| {
        let (left, right) = best_ordered.split_at(split_at);
        SplitCandidate {
            feature_index,
            threshold: f64::midpoint(left[split_at - 1].0, right[0].0),
            weighted_impurity: best_score,
            left_rows: left.iter().map(|&(_, row)| row).collect(),
            right_rows: right.iter().map(|&(_, row)| row).collect(),
        }
    })
}

/// Recursively grows a binary decision tree.
///
/// `feature_sampler` is invoked with the total feature count immediately
/// before searching for each split and returns the candidate feature indices
/// to consider; a plain decision tree offers every feature at every split,
/// while a random-forest member tree offers a freshly drawn random subset.
///
/// Splitting stops when the node is pure (its impurity is `0`), the sample
/// count is below `min_samples_split`, the depth budget is exhausted, or no
/// split respects `min_samples_leaf`.
pub(crate) fn build_tree<C, FeatureSampler>(
    records: ArrayView2<'_, f64>,
    rows: Vec<usize>,
    depth: usize,
    limits: &GrowthLimits,
    criterion: &C,
    feature_sampler: &mut FeatureSampler,
) -> Node<C::Leaf>
where
    C: Criterion,
    FeatureSampler: FnMut(usize) -> Vec<usize>,
{
    let depth_exhausted = limits.max_depth.is_some_and(|max| depth >= max);
    if rows.len() < limits.min_samples_split || depth_exhausted {
        return Node::Leaf(criterion.leaf(&rows));
    }

    let mut statistics = criterion.empty();
    for &row in &rows {
        criterion.add(&mut statistics, row);
    }
    let node_impurity = criterion.impurity(&statistics);

    if node_impurity > 0.0 {
        let n_samples = rows.len();
        let candidate_features = feature_sampler(records.ncols());
        if let Some(split) = best_split(
            records,
            &rows,
            &candidate_features,
            limits.min_samples_leaf,
            criterion.weight(&statistics),
            criterion,
        ) {
            let left = build_tree(
                records,
                split.left_rows,
                depth + 1,
                limits,
                criterion,
                feature_sampler,
            );
            let right = build_tree(
                records,
                split.right_rows,
                depth + 1,
                limits,
                criterion,
                feature_sampler,
            );
            #[allow(clippy::cast_precision_loss)]
            let mean_weight = criterion.weight(&statistics) / n_samples as f64;
            return Node::Split {
                feature_index: split.feature_index,
                threshold: split.threshold,
                n_samples,
                impurity_decrease: (node_impurity - split.weighted_impurity) * mean_weight,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
    }

    Node::Leaf(criterion.leaf(&rows))
}

pub(crate) fn validate_min_samples_split(min_samples_split: usize) -> Result<()> {
    if min_samples_split < 2 {
        return Err(MlError::InvalidMinSamplesSplit(min_samples_split));
    }
    Ok(())
}

pub(crate) fn validate_min_samples_leaf(min_samples_leaf: usize) -> Result<()> {
    if min_samples_leaf == 0 {
        return Err(MlError::InvalidMinSamplesLeaf(min_samples_leaf));
    }
    Ok(())
}

/// Gini impurity of the sample-weighted class distribution, with leaves
/// holding class probabilities in class-index order.
///
/// Every row carries the weight recorded at its index in `weights`; a uniform
/// weight of one for every row gives plain (unweighted) Gini impurity.
pub(crate) struct GiniCriterion<'a> {
    pub(crate) encoded: &'a Array1<usize>,
    pub(crate) n_classes: usize,
    pub(crate) weights: ArrayView1<'a, f64>,
}

/// Weight accumulated per class and overall.
pub(crate) struct ClassWeights {
    per_class: Vec<f64>,
    total: f64,
}

impl Criterion for GiniCriterion<'_> {
    type Leaf = Array1<f64>;
    type Statistics = ClassWeights;

    fn empty(&self) -> ClassWeights {
        ClassWeights {
            per_class: vec![0.0; self.n_classes],
            total: 0.0,
        }
    }

    fn add(&self, statistics: &mut ClassWeights, row: usize) {
        let weight = self.weights[row];
        statistics.per_class[self.encoded[row]] += weight;
        statistics.total += weight;
    }

    fn weight(&self, statistics: &ClassWeights) -> f64 {
        statistics.total
    }

    fn impurity(&self, statistics: &ClassWeights) -> f64 {
        1.0 - statistics
            .per_class
            .iter()
            .map(|&weight| {
                let fraction = weight / statistics.total;
                fraction * fraction
            })
            .sum::<f64>()
    }

    fn leaf(&self, rows: &[usize]) -> Array1<f64> {
        let mut statistics = self.empty();
        for &row in rows {
            self.add(&mut statistics, row);
        }
        let total = statistics.total;
        Array1::from_vec(statistics.per_class).mapv_into(|weight| weight / total)
    }
}

/// Weighted variance of the targets, with leaves holding their weighted mean.
pub(crate) struct VarianceCriterion<'a> {
    pub(crate) targets: &'a Array1<f64>,
    pub(crate) weights: ArrayView1<'a, f64>,
}

/// Weighted Welford running mean and sum of squared deviations.
pub(crate) struct Moments {
    weight: f64,
    mean: f64,
    squared_deviations: f64,
}

impl Criterion for VarianceCriterion<'_> {
    type Leaf = f64;
    type Statistics = Moments;

    fn empty(&self) -> Moments {
        Moments {
            weight: 0.0,
            mean: 0.0,
            squared_deviations: 0.0,
        }
    }

    fn add(&self, statistics: &mut Moments, row: usize) {
        let target = self.targets[row];
        let deviation = target - statistics.mean;
        let weight = self.weights[row];
        statistics.weight += weight;
        statistics.mean += deviation * weight / statistics.weight;
        statistics.squared_deviations += weight * deviation * (target - statistics.mean);
    }

    fn weight(&self, statistics: &Moments) -> f64 {
        statistics.weight
    }

    fn impurity(&self, statistics: &Moments) -> f64 {
        statistics.squared_deviations / statistics.weight
    }

    fn leaf(&self, rows: &[usize]) -> f64 {
        let total: f64 = rows.iter().map(|&row| self.weights[row]).sum();
        rows.iter()
            .map(|&row| self.targets[row] * self.weights[row])
            .sum::<f64>()
            / total
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::*;

    /// Small deterministic generator, so these tests need no dependencies.
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, bound: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            u32::try_from(self.0 >> 33).unwrap() % bound
        }

        fn unit(&mut self) -> f64 {
            f64::from(self.below(1_000_003)) / 1_000_003.0
        }
    }

    /// Scores every admissible threshold by recomputing both partitions from
    /// scratch, returning `(feature, threshold, score)` for each.
    fn exhaustive_scores<C: Criterion>(
        records: &Array2<f64>,
        rows: &[usize],
        min_samples_leaf: usize,
        criterion: &C,
    ) -> Vec<(usize, f64, f64)> {
        let statistics_of = |subset: &[usize]| {
            let mut statistics = criterion.empty();
            for &row in subset {
                criterion.add(&mut statistics, row);
            }
            (
                criterion.weight(&statistics),
                criterion.impurity(&statistics),
            )
        };
        let mut scores = Vec::new();
        for feature in 0..records.ncols() {
            let mut values: Vec<f64> = rows.iter().map(|&row| records[[row, feature]]).collect();
            values.sort_by(f64::total_cmp);
            values.dedup();
            for pair in values.windows(2) {
                let threshold = f64::midpoint(pair[0], pair[1]);
                let (left, right): (Vec<usize>, Vec<usize>) = rows
                    .iter()
                    .partition(|&&row| records[[row, feature]] <= threshold);
                if left.len() < min_samples_leaf || right.len() < min_samples_leaf {
                    continue;
                }
                let (left_weight, left_impurity) = statistics_of(&left);
                let (right_weight, right_impurity) = statistics_of(&right);
                scores.push((
                    feature,
                    threshold,
                    (left_weight * left_impurity + right_weight * right_impurity)
                        / (left_weight + right_weight),
                ));
            }
        }
        scores
    }

    fn assert_matches_exhaustive<C: Criterion>(
        records: &Array2<f64>,
        rows: &[usize],
        min_samples_leaf: usize,
        criterion: &C,
    ) {
        let features: Vec<usize> = (0..records.ncols()).collect();
        let mut statistics = criterion.empty();
        for &row in rows {
            criterion.add(&mut statistics, row);
        }
        let split = best_split(
            records.view(),
            rows,
            &features,
            min_samples_leaf,
            criterion.weight(&statistics),
            criterion,
        );
        let scores = exhaustive_scores(records, rows, min_samples_leaf, criterion);
        let Some(split) = split else {
            assert_eq!(scores, []);
            return;
        };

        let lowest = scores
            .iter()
            .map(|entry| entry.2)
            .fold(f64::INFINITY, f64::min);
        assert!((split.weighted_impurity - lowest).abs() < 1.0e-12);
        let chosen = scores
            .iter()
            .find(|entry| {
                entry.0 == split.feature_index && entry.1.to_bits() == split.threshold.to_bits()
            })
            .expect("the chosen split must be admissible");
        assert!((chosen.2 - lowest).abs() < 1.0e-12);

        // The reported partitions are exactly what the threshold produces.
        assert_eq!(split.left_rows.len() + split.right_rows.len(), rows.len());
        assert!(split.left_rows.len() >= min_samples_leaf);
        assert!(split.right_rows.len() >= min_samples_leaf);
        let value = |row: usize| records[[row, split.feature_index]];
        assert!(split.left_rows.iter().all(|&r| value(r) <= split.threshold));
        assert!(split.right_rows.iter().all(|&r| value(r) > split.threshold));
    }

    #[test]
    fn split_search_matches_exhaustive_scoring() {
        let mut random = Lcg(7);
        for case in 0..200_u32 {
            let n_samples = 2 + random.below(40) as usize;
            // Few distinct values, so ties and constant features are common.
            let levels = 1 + random.below(12);
            let records =
                Array2::from_shape_fn((n_samples, 3), |_| f64::from(random.below(levels)));
            // Repeated rows, as in a random forest's bootstrap sample.
            let rows: Vec<usize> = (0..n_samples)
                .map(|row| {
                    if case % 2 == 0 {
                        row
                    } else {
                        random.below(u32::try_from(n_samples).unwrap()) as usize
                    }
                })
                .collect();
            let min_samples_leaf = 1 + random.below(5) as usize;
            let encoded = Array1::from_shape_fn(n_samples, |_| random.below(3) as usize);
            let weights = Array1::from_shape_fn(n_samples, |_| 0.01 + random.unit());
            let targets = Array1::from_shape_fn(n_samples, |_| random.unit());

            let gini = GiniCriterion {
                encoded: &encoded,
                n_classes: 3,
                weights: weights.view(),
            };
            assert_matches_exhaustive(&records, &rows, min_samples_leaf, &gini);
            let variance = VarianceCriterion {
                targets: &targets,
                weights: weights.view(),
            };
            assert_matches_exhaustive(&records, &rows, min_samples_leaf, &variance);
        }
    }

    #[test]
    fn criteria_match_their_definitions() {
        let encoded = Array1::from_vec(vec![0, 1, 1]);
        let weights = Array1::from_vec(vec![1.0, 1.0, 2.0]);
        let gini = GiniCriterion {
            encoded: &encoded,
            n_classes: 2,
            weights: weights.view(),
        };
        let mut classes = gini.empty();
        (0..3).for_each(|row| gini.add(&mut classes, row));
        assert!((gini.weight(&classes) - 4.0).abs() < 1.0e-12);
        assert!((gini.impurity(&classes) - 0.375).abs() < 1.0e-12);

        let targets = Array1::from_vec(vec![1.0, 2.0, 6.0]);
        let weights = Array1::from_vec(vec![1.0, 1.0, 2.0]);
        let variance = VarianceCriterion {
            targets: &targets,
            weights: weights.view(),
        };
        let mut moments = variance.empty();
        (0..3).for_each(|row| variance.add(&mut moments, row));
        assert!((variance.impurity(&moments) - 5.187_5).abs() < 1.0e-12);
        assert!((variance.leaf(&[0, 1, 2]) - 3.75).abs() < 1.0e-12);
    }

    #[test]
    fn small_partitions_keep_precision_beside_an_outlier() {
        // Deriving the right partition by subtracting row 0 from the node's
        // sum of squares would lose the other rows' variance entirely.
        let records = Array2::from_shape_fn((4, 1), |(row, _)| [0.0, 1.0, 1.0, 2.0][row]);
        let targets = Array1::from_vec(vec![1.0e9, 0.0, 1.0, 1.0]);
        let weights = Array1::ones(4);
        let variance = VarianceCriterion {
            targets: &targets,
            weights: weights.view(),
        };
        let split = best_split(records.view(), &[0, 1, 2, 3], &[0], 1, 4.0, &variance)
            .expect("a split exists");
        assert_eq!(split.left_rows, vec![0]);
        assert_eq!(split.right_rows, vec![1, 2, 3]);
        // Isolating row 0 leaves squared deviations of 2 / 3 over 4 rows.
        assert!((split.weighted_impurity - 1.0 / 6.0).abs() < 1.0e-12);
    }
}
