//! Grows one tree on binned features, always splitting the leaf whose best
//! split reduces the loss the most.

// ndarray views are lightweight descriptors and are passed by value.
#![allow(clippy::needless_pass_by_value)]

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use ndarray::ArrayView1;

use super::binning::BinnedFeatures;

/// A split leaving less Hessian than this on either side is not considered.
const MINIMUM_CHILD_HESSIAN: f64 = 1e-3;
/// Keeps a Newton step finite when a leaf has almost no curvature.
const HESSIAN_GUARD: f64 = 1e-15;
/// Below this many binned values, starting threads costs more than it saves.
#[cfg(feature = "parallel")]
const MINIMUM_PARALLEL_VALUES: usize = 50_000;

/// A node of a fitted tree. Children are stored after their parent.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) enum Node {
    Leaf {
        value: f64,
    },
    Split {
        feature: usize,
        /// Values up to and including this go left.
        threshold: f64,
        missing_left: bool,
        left: usize,
        right: usize,
    },
}

/// A fitted tree, with its root first.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    pub(super) fn predict(&self, row: ArrayView1<'_, f64>) -> f64 {
        let mut index = 0;
        loop {
            match self.nodes[index] {
                Node::Leaf { value } => return value,
                Node::Split {
                    feature,
                    threshold,
                    missing_left,
                    left,
                    right,
                } => {
                    let value = row[feature];
                    let goes_left = if value.is_nan() {
                        missing_left
                    } else {
                        value <= threshold
                    };
                    index = if goes_left { left } else { right };
                }
            }
        }
    }

    pub(super) fn n_leaves(&self) -> usize {
        self.nodes
            .iter()
            .filter(|node| matches!(node, Node::Leaf { .. }))
            .count()
    }
}

/// Limits and shrinkage shared by every tree of an ensemble.
#[derive(Clone, Copy, Debug)]
pub(super) struct Growth {
    pub(super) max_leaf_nodes: usize,
    pub(super) max_depth: Option<usize>,
    pub(super) min_samples_leaf: usize,
    pub(super) l2_regularization: f64,
    pub(super) learning_rate: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    gradient: f64,
    hessian: f64,
    count: usize,
}

impl Sums {
    fn add(&mut self, other: Self) {
        self.gradient += other.gradient;
        self.hessian += other.hessian;
        self.count += other.count;
    }

    fn minus(self, other: Self) -> Self {
        Self {
            gradient: self.gradient - other.gradient,
            hessian: self.hessian - other.hessian,
            count: self.count - other.count,
        }
    }
}

/// Per-bin sums for every feature.
type Histograms = Vec<Vec<Sums>>;

#[derive(Clone, Copy)]
struct Split {
    gain: f64,
    feature: usize,
    /// The last value bin that goes left.
    bin: usize,
    missing_left: bool,
    left: Sums,
    right: Sums,
}

/// A leaf that may still be split.
struct Candidate {
    node: usize,
    depth: usize,
    rows: Vec<usize>,
    histograms: Histograms,
    split: Split,
}

/// Everything one tree is grown from. `gradients` and `hessians` hold the
/// loss derivatives of every row, already multiplied by the row's weight.
pub(super) struct Grower<'a> {
    pub(super) binned: &'a BinnedFeatures,
    pub(super) gradients: &'a [f64],
    pub(super) hessians: &'a [f64],
    pub(super) growth: Growth,
}

impl Grower<'_> {
    /// Grows a tree and adds its output for every training row to `scores`.
    pub(super) fn grow(&self, scores: &mut [f64]) -> Tree {
        let rows: Vec<usize> = (0..self.gradients.len()).collect();
        let sums = self.sum(&rows);
        let mut nodes = vec![self.leaf(sums)];
        let mut candidates: Vec<Candidate> = Vec::new();
        // Rows of leaves that are finished, with the leaf's node.
        let mut finished: Vec<(usize, Vec<usize>)> = Vec::new();

        if self.may_split(rows.len(), 0) {
            let histograms = self.histograms(&rows);
            self.consider(0, 0, rows, sums, histograms, &mut candidates, &mut finished);
        } else {
            finished.push((0, rows));
        }

        let mut leaves = 1;
        while leaves < self.growth.max_leaf_nodes {
            // The earliest candidate wins a tie, which keeps fits repeatable.
            let Some(best) = (0..candidates.len()).reduce(|best, next| {
                if candidates[next].split.gain > candidates[best].split.gain {
                    next
                } else {
                    best
                }
            }) else {
                break;
            };
            let candidate = candidates.remove(best);
            self.apply(candidate, &mut nodes, &mut candidates, &mut finished);
            leaves += 1;
        }

        finished.extend(candidates.into_iter().map(|leaf| (leaf.node, leaf.rows)));
        for (node, rows) in finished {
            if let Node::Leaf { value } = nodes[node] {
                for row in rows {
                    scores[row] += value;
                }
            }
        }
        Tree { nodes }
    }

    /// Splits a candidate leaf in two.
    fn apply(
        &self,
        candidate: Candidate,
        nodes: &mut Vec<Node>,
        candidates: &mut Vec<Candidate>,
        finished: &mut Vec<(usize, Vec<usize>)>,
    ) {
        let Candidate {
            node,
            depth,
            rows,
            histograms,
            split,
            ..
        } = candidate;
        let column = &self.binned.columns[split.feature];
        let missing_bin = self.binned.value_bins(split.feature);
        let (left_rows, right_rows): (Vec<usize>, Vec<usize>) =
            rows.into_iter().partition(|&row| {
                let bin = usize::from(column[row]);
                if bin == missing_bin {
                    split.missing_left
                } else {
                    bin <= split.bin
                }
            });

        let left = nodes.len();
        let right = left + 1;
        nodes.push(self.leaf(split.left));
        nodes.push(self.leaf(split.right));
        nodes[node] = Node::Split {
            feature: split.feature,
            // Past the last threshold, only missing values are on the right.
            threshold: self.binned.thresholds[split.feature]
                .get(split.bin)
                .copied()
                .unwrap_or(f64::MAX),
            missing_left: split.missing_left,
            left,
            right,
        };

        let depth = depth + 1;
        if !self.may_split(left_rows.len(), depth) && !self.may_split(right_rows.len(), depth) {
            finished.push((left, left_rows));
            finished.push((right, right_rows));
            return;
        }
        // Count the smaller child's rows and subtract to get its sibling's.
        let left_is_smaller = left_rows.len() <= right_rows.len();
        let smaller = self.histograms(if left_is_smaller {
            &left_rows
        } else {
            &right_rows
        });
        let larger: Histograms = histograms
            .into_iter()
            .zip(&smaller)
            .map(|(parent, child)| {
                parent
                    .into_iter()
                    .zip(child)
                    .map(|(parent, &child)| parent.minus(child))
                    .collect()
            })
            .collect();
        let (left_histograms, right_histograms) = if left_is_smaller {
            (smaller, larger)
        } else {
            (larger, smaller)
        };
        for (node, rows, sums, histograms) in [
            (left, left_rows, split.left, left_histograms),
            (right, right_rows, split.right, right_histograms),
        ] {
            if self.may_split(rows.len(), depth) {
                self.consider(node, depth, rows, sums, histograms, candidates, finished);
            } else {
                finished.push((node, rows));
            }
        }
    }

    /// Keeps a leaf as a candidate when some split of it reduces the loss.
    #[allow(clippy::too_many_arguments)]
    fn consider(
        &self,
        node: usize,
        depth: usize,
        rows: Vec<usize>,
        sums: Sums,
        histograms: Histograms,
        candidates: &mut Vec<Candidate>,
        finished: &mut Vec<(usize, Vec<usize>)>,
    ) {
        match self.best_split(sums, &histograms) {
            Some(split) => candidates.push(Candidate {
                node,
                depth,
                rows,
                histograms,
                split,
            }),
            None => finished.push((node, rows)),
        }
    }

    fn may_split(&self, rows: usize, depth: usize) -> bool {
        rows / 2 >= self.growth.min_samples_leaf
            && self.growth.max_depth.is_none_or(|limit| depth < limit)
    }

    fn leaf(&self, sums: Sums) -> Node {
        let curvature = sums.hessian + self.growth.l2_regularization + HESSIAN_GUARD;
        Node::Leaf {
            value: -self.growth.learning_rate * sums.gradient / curvature,
        }
    }

    fn sum(&self, rows: &[usize]) -> Sums {
        rows.iter().fold(Sums::default(), |mut sums, &row| {
            sums.gradient += self.gradients[row];
            sums.hessian += self.hessians[row];
            sums.count += 1;
            sums
        })
    }

    fn histogram(&self, feature: usize, rows: &[usize]) -> Vec<Sums> {
        let column = &self.binned.columns[feature];
        // The value bins and then the missing bin.
        let mut histogram = vec![Sums::default(); self.binned.value_bins(feature) + 1];
        for &row in rows {
            let bin = &mut histogram[usize::from(column[row])];
            bin.gradient += self.gradients[row];
            bin.hessian += self.hessians[row];
            bin.count += 1;
        }
        histogram
    }

    fn histograms(&self, rows: &[usize]) -> Histograms {
        let features = self.binned.columns.len();
        #[cfg(feature = "parallel")]
        if rows.len().saturating_mul(features) >= MINIMUM_PARALLEL_VALUES {
            return (0..features)
                .into_par_iter()
                .map(|feature| self.histogram(feature, rows))
                .collect();
        }
        (0..features)
            .map(|feature| self.histogram(feature, rows))
            .collect()
    }

    /// Finds the split that reduces the loss the most, trying missing values
    /// on both sides of every threshold.
    fn best_split(&self, total: Sums, histograms: &Histograms) -> Option<Split> {
        let score = |sums: Sums| {
            sums.gradient * sums.gradient
                / (sums.hessian + self.growth.l2_regularization + HESSIAN_GUARD)
        };
        let allowed = |sums: Sums| {
            sums.count >= self.growth.min_samples_leaf && sums.hessian >= MINIMUM_CHILD_HESSIAN
        };
        let parent = score(total);
        let mut best: Option<Split> = None;

        for (feature, histogram) in histograms.iter().enumerate() {
            let Some((&missing, values)) = histogram.split_last() else {
                continue;
            };
            let mut below = Sums::default();
            for (bin, &sums) in values.iter().enumerate() {
                below.add(sums);
                // After the last value bin, the only split left separates
                // missing values from observed ones.
                if bin + 1 == values.len() && missing.count == 0 {
                    break;
                }
                for missing_left in [false, true] {
                    if missing_left && missing.count == 0 {
                        continue;
                    }
                    let mut left = below;
                    if missing_left {
                        left.add(missing);
                    }
                    let right = total.minus(left);
                    if !allowed(left) || !allowed(right) {
                        continue;
                    }
                    let gain = score(left) + score(right) - parent;
                    if gain > best.map_or(0.0, |split| split.gain) {
                        best = Some(Split {
                            gain,
                            feature,
                            bin,
                            // Without missing values here, later ones follow
                            // the larger child.
                            missing_left: if missing.count == 0 {
                                left.count > right.count
                            } else {
                                missing_left
                            },
                            left,
                            right,
                        });
                    }
                }
            }
        }
        best
    }
}
