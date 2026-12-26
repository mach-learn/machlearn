//! The boosting loop and the fitted ensemble it produces.

// ndarray views are lightweight descriptors and are passed by value.
#![allow(clippy::needless_pass_by_value)]
// Row counts are converted to `f64` to average losses.
#![allow(clippy::cast_precision_loss)]

use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

use super::{
    binning::BinnedFeatures,
    grower::{Grower, Growth, Tree},
    settings::Settings,
};
use machlearn_core::core::{MlError, Result, validate_feature_count, validate_features_allow_nan};

/// What is being predicted, with the training targets.
pub(super) enum Objective {
    /// Half the squared error.
    SquaredError(Vec<f64>),
    /// Log loss. Every row holds the index of its class; two classes share one
    /// score and more get a score each.
    LogLoss { classes: Vec<usize>, count: usize },
}

impl Objective {
    fn outputs(&self) -> usize {
        match self {
            Self::LogLoss { count, .. } if *count > 2 => *count,
            _ => 1,
        }
    }

    /// The constant score that minimizes the weighted loss on `rows`.
    fn baseline(&self, rows: &[usize], weights: &[f64]) -> Vec<f64> {
        let total: f64 = rows.iter().map(|&row| weights[row]).sum();
        match self {
            Self::SquaredError(targets) => {
                vec![
                    rows.iter()
                        .map(|&row| targets[row] * weights[row])
                        .sum::<f64>()
                        / total,
                ]
            }
            Self::LogLoss { classes, count } => {
                let mut shares = vec![0.0; *count];
                for &row in rows {
                    shares[classes[row]] += weights[row] / total;
                }
                if *count == 2 {
                    return vec![(shares[1] / shares[0]).ln()];
                }
                let logarithms: Vec<f64> = shares.iter().map(|share| share.ln()).collect();
                let mean = logarithms.iter().sum::<f64>() / *count as f64;
                logarithms.iter().map(|value| value - mean).collect()
            }
        }
    }

    /// Fills the weighted first and second derivatives of the loss for every
    /// output, from the scores of `rows`, stored row after row.
    fn derivatives(
        &self,
        rows: &[usize],
        weights: &[f64],
        scores: &[Vec<f64>],
        gradients: &mut [Vec<f64>],
        hessians: &mut [Vec<f64>],
    ) {
        let mut probabilities = vec![0.0; scores.len()];
        for (position, &row) in rows.iter().enumerate() {
            let weight = weights[row];
            match self {
                Self::SquaredError(targets) => {
                    gradients[0][position] = (scores[0][position] - targets[row]) * weight;
                    hessians[0][position] = weight;
                }
                Self::LogLoss { classes, count: 2 } => {
                    let probability = sigmoid(scores[0][position]);
                    let target = if classes[row] == 1 { 1.0 } else { 0.0 };
                    gradients[0][position] = (probability - target) * weight;
                    hessians[0][position] = probability * (1.0 - probability) * weight;
                }
                Self::LogLoss { classes, .. } => {
                    for (probability, score) in probabilities.iter_mut().zip(scores) {
                        *probability = score[position];
                    }
                    softmax(&mut probabilities);
                    for (class, &probability) in probabilities.iter().enumerate() {
                        let target = if classes[row] == class { 1.0 } else { 0.0 };
                        gradients[class][position] = (probability - target) * weight;
                        hessians[class][position] = probability * (1.0 - probability) * weight;
                    }
                }
            }
        }
    }

    /// The weighted mean loss of `rows`.
    fn loss(&self, rows: &[usize], weights: &[f64], scores: &[Vec<f64>]) -> f64 {
        let mut total = 0.0;
        let mut weight_total = 0.0;
        for (position, &row) in rows.iter().enumerate() {
            let loss = match self {
                Self::SquaredError(targets) => (scores[0][position] - targets[row]).powi(2) / 2.0,
                Self::LogLoss { classes, count: 2 } => {
                    let score = scores[0][position];
                    let target = if classes[row] == 1 { 1.0 } else { 0.0 };
                    score.max(0.0) + (-score.abs()).exp().ln_1p() - target * score
                }
                Self::LogLoss { classes, .. } => {
                    let largest = scores
                        .iter()
                        .map(|score| score[position])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let sum: f64 = scores
                        .iter()
                        .map(|score| (score[position] - largest).exp())
                        .sum();
                    largest + sum.ln() - scores[classes[row]][position]
                }
            };
            total += loss * weights[row];
            weight_total += weights[row];
        }
        total / weight_total
    }
}

pub(super) fn sigmoid(score: f64) -> f64 {
    if score >= 0.0 {
        1.0 / (1.0 + (-score).exp())
    } else {
        let exponential = score.exp();
        exponential / (1.0 + exponential)
    }
}

/// Turns scores into probabilities in place.
pub(super) fn softmax(scores: &mut [f64]) {
    let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for score in scores.iter_mut() {
        *score = (*score - largest).exp();
    }
    let sum: f64 = scores.iter().sum();
    for score in scores.iter_mut() {
        *score /= sum;
    }
}

/// Splits rows into training and validation rows. With classes, every class
/// keeps its share in both, and at least one training row.
fn split_rows(
    objective: &Objective,
    n_rows: usize,
    fraction: f64,
    seed: u64,
) -> Result<[Vec<usize>; 2]> {
    let mut groups = match objective {
        Objective::SquaredError(_) => vec![(0..n_rows).collect::<Vec<_>>()],
        Objective::LogLoss { classes, count } => {
            let mut groups = vec![Vec::new(); *count];
            for (row, &class) in classes.iter().enumerate() {
                groups[class].push(row);
            }
            groups
        }
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut training = Vec::with_capacity(n_rows);
    let mut validation = Vec::new();
    for group in &mut groups {
        group.shuffle(&mut rng);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let held_out = ((group.len() as f64 * fraction).round() as usize).min(group.len() - 1);
        validation.extend_from_slice(&group[..held_out]);
        training.extend_from_slice(&group[held_out..]);
    }
    if validation.is_empty() {
        return Err(MlError::InsufficientSamples {
            required: n_rows + 1,
            actual: n_rows,
        });
    }
    training.sort_unstable();
    validation.sort_unstable();
    Ok([training, validation])
}

/// The trees of a fitted estimator.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Ensemble {
    baseline: Vec<f64>,
    /// One tree per output for every iteration.
    iterations: Vec<Vec<Tree>>,
    n_features: usize,
    training_losses: Vec<f64>,
    validation_losses: Vec<f64>,
}

impl Ensemble {
    /// Boosts trees on `records`, in which `NaN` marks a missing value.
    /// Every weight must be positive.
    pub(super) fn fit(
        settings: &Settings,
        records: ArrayView2<'_, f64>,
        objective: &Objective,
        weights: &[f64],
    ) -> Result<Self> {
        let (training, validation) = match settings.early_stopping {
            Some(stopping) => {
                let [training, validation] = split_rows(
                    objective,
                    records.nrows(),
                    stopping.validation_fraction(),
                    settings.seed,
                )?;
                (training, validation)
            }
            None => ((0..records.nrows()).collect(), Vec::new()),
        };
        let binned = if validation.is_empty() {
            BinnedFeatures::new(records, settings.max_bins)
        } else {
            BinnedFeatures::new(records.select(Axis(0), &training).view(), settings.max_bins)
        };

        let baseline = objective.baseline(&training, weights);
        if baseline.iter().any(|value| !value.is_finite()) {
            return Err(MlError::NonFinitePrediction { index: 0 });
        }
        let start = |rows: &[usize]| -> Vec<Vec<f64>> {
            baseline
                .iter()
                .map(|&value| vec![value; rows.len()])
                .collect()
        };
        let mut scores = start(&training);
        let mut validation_scores = start(&validation);
        let mut training_losses = vec![objective.loss(&training, weights, &scores)];
        let mut validation_losses = Vec::new();
        if !validation.is_empty() {
            validation_losses.push(objective.loss(&validation, weights, &validation_scores));
        }

        let outputs = objective.outputs();
        let mut gradients = vec![vec![0.0; training.len()]; outputs];
        let mut hessians = gradients.clone();
        let mut iterations = Vec::new();
        for _iteration in 0..settings.max_iterations {
            objective.derivatives(&training, weights, &scores, &mut gradients, &mut hessians);
            let trees: Vec<Tree> = (0..outputs)
                .map(|output| {
                    Grower {
                        binned: &binned,
                        gradients: &gradients[output],
                        hessians: &hessians[output],
                        growth: Growth {
                            max_leaf_nodes: settings.max_leaf_nodes,
                            max_depth: settings.max_depth,
                            min_samples_leaf: settings.min_samples_leaf,
                            l2_regularization: settings.l2_regularization,
                            learning_rate: settings.learning_rate,
                        },
                    }
                    .grow(&mut scores[output])
                })
                .collect();

            let loss = objective.loss(&training, weights, &scores);
            if !loss.is_finite() {
                return Err(MlError::NonFinitePrediction {
                    index: iterations.len(),
                });
            }
            training_losses.push(loss);
            for (tree, scores) in trees.iter().zip(&mut validation_scores) {
                for (score, &row) in scores.iter_mut().zip(&validation) {
                    *score += tree.predict(records.row(row));
                }
            }
            iterations.push(trees);

            if let Some(stopping) = settings.early_stopping {
                validation_losses.push(objective.loss(&validation, weights, &validation_scores));
                if stopping.should_stop(&validation_losses) {
                    break;
                }
            }
        }

        Ok(Self {
            baseline,
            iterations,
            n_features: records.ncols(),
            training_losses,
            validation_losses,
        })
    }

    /// One row per record and one column per output.
    pub(super) fn scores(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        validate_features_allow_nan(records)?;
        validate_feature_count(records.ncols(), self.n_features)?;

        let mut scores = Array2::zeros((records.nrows(), self.baseline.len()));
        for (index, (mut row, record)) in scores
            .rows_mut()
            .into_iter()
            .zip(records.rows())
            .enumerate()
        {
            row.assign(&Array1::from_vec(self.baseline.clone()));
            for trees in &self.iterations {
                for (score, tree) in row.iter_mut().zip(trees) {
                    *score += tree.predict(record);
                }
            }
            if row.iter().any(|score| !score.is_finite()) {
                return Err(MlError::NonFinitePrediction { index });
            }
        }
        Ok(scores)
    }

    pub(super) const fn n_features(&self) -> usize {
        self.n_features
    }

    pub(super) fn n_iterations(&self) -> usize {
        self.iterations.len()
    }

    pub(super) fn n_leaves(&self) -> usize {
        self.iterations.iter().flatten().map(Tree::n_leaves).sum()
    }

    pub(super) fn training_losses(&self) -> &[f64] {
        &self.training_losses
    }

    pub(super) fn validation_losses(&self) -> &[f64] {
        &self.validation_losses
    }
}

/// Adds the accessors of an [`Ensemble`] to a fitted estimator.
macro_rules! ensemble_accessors {
    () => {
        /// Returns the number of input features seen during fitting.
        #[must_use]
        pub const fn n_features(&self) -> usize {
            self.ensemble.n_features()
        }

        /// Returns the number of boosting iterations that were run.
        #[must_use]
        pub fn n_iterations(&self) -> usize {
            self.ensemble.n_iterations()
        }

        /// Returns the number of leaves summed over every tree.
        #[must_use]
        pub fn n_leaves(&self) -> usize {
            self.ensemble.n_leaves()
        }

        /// Returns the weighted mean training loss before the first iteration
        /// and after each one.
        #[must_use]
        pub fn training_losses(&self) -> &[f64] {
            self.ensemble.training_losses()
        }

        /// Returns the validation loss before the first iteration and after
        /// each one. It is empty without early stopping.
        #[must_use]
        pub fn validation_losses(&self) -> &[f64] {
            self.ensemble.validation_losses()
        }
    };
}

pub(super) use ensemble_accessors;
