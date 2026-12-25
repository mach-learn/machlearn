//! Integration tests for sample weights in the evaluation metrics.

use approx::assert_abs_diff_eq;
use machlearn::{
    Averaging, ClassificationMetricOptions, MlError, Result, ZeroDivision, accuracy_score,
    accuracy_score_with_weights, binary_log_loss, binary_log_loss_with_weights,
    classification_report_with_weights, confusion_matrix, confusion_matrix_with_weights,
    f1_score_with_options, f1_score_with_weights, mean_absolute_error,
    mean_absolute_error_with_weights, mean_squared_error, mean_squared_error_with_weights,
    multiclass_log_loss, multiclass_log_loss_with_weights, precision_score_with_options,
    precision_score_with_weights, r2_score, r2_score_with_weights, recall_score_with_options,
    recall_score_with_weights, roc_auc_score, roc_auc_score_ovr, roc_auc_score_ovr_with_weights,
    roc_auc_score_with_weights, root_mean_squared_error, root_mean_squared_error_with_weights,
};
use ndarray::{Array1, Array2, Axis, array};

/// Actual and predicted values for every kind of metric, one row per entry.
struct Outcomes {
    classes: Array1<usize>,
    predicted_classes: Array1<usize>,
    class_probabilities: Array2<f64>,
    labels: Array1<usize>,
    positive_probabilities: Array1<f64>,
    values: Array1<f64>,
    predicted_values: Array1<f64>,
}

impl Outcomes {
    fn new() -> Self {
        Self {
            classes: array![0, 0, 1, 0, 1, 1, 2, 1, 2, 2, 1, 1],
            predicted_classes: array![0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 0, 1],
            class_probabilities: array![
                [0.6, 0.3, 0.1],
                [0.5, 0.3, 0.2],
                [0.2, 0.7, 0.1],
                [0.3, 0.4, 0.3],
                [0.1, 0.6, 0.3],
                [0.2, 0.5, 0.3],
                [0.1, 0.2, 0.7],
                [0.3, 0.3, 0.4],
                [0.2, 0.2, 0.6],
                [0.4, 0.1, 0.5],
                [0.1, 0.8, 0.1],
                [0.25, 0.5, 0.25]
            ],
            labels: array![0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1],
            // Includes a three-way tie between both labels.
            positive_probabilities: array![
                0.2, 0.4, 0.7, 0.4, 0.4, 0.9, 0.8, 0.6, 0.3, 0.1, 0.7, 0.95
            ],
            values: array![1.3, 2.9, 0.4, 3.1, 3.8, 2.2, 2.7, 3.3, 1.9, 8.7, 8.1, 9.6],
            predicted_values: array![1.0, 3.1, 0.9, 2.6, 3.9, 2.0, 3.3, 3.0, 2.2, 8.0, 8.8, 9.1],
        }
    }

    fn select(&self, rows: &[usize]) -> Self {
        Self {
            classes: self.classes.select(Axis(0), rows),
            predicted_classes: self.predicted_classes.select(Axis(0), rows),
            class_probabilities: self.class_probabilities.select(Axis(0), rows),
            labels: self.labels.select(Axis(0), rows),
            positive_probabilities: self.positive_probabilities.select(Axis(0), rows),
            values: self.values.select(Axis(0), rows),
            predicted_values: self.predicted_values.select(Axis(0), rows),
        }
    }

    /// Every metric without weights.
    fn plain(&self) -> Vec<(&'static str, f64)> {
        let (classes, predicted) = (self.classes.view(), self.predicted_classes.view());
        let (labels, positive) = (self.labels.view(), self.positive_probabilities.view());
        let (values, estimates) = (self.values.view(), self.predicted_values.view());
        let probabilities = self.class_probabilities.view();
        let mut scores = vec![
            ("accuracy", accuracy_score(classes, predicted)),
            ("log loss", binary_log_loss(labels, positive, &1)),
            ("auc", roc_auc_score(labels, positive, &1)),
            (
                "multiclass log loss",
                multiclass_log_loss(classes, probabilities, &[0, 1, 2]),
            ),
            (
                "multiclass auc",
                roc_auc_score_ovr(classes, probabilities, &[0, 1, 2]),
            ),
            ("mse", mean_squared_error(values, estimates)),
            ("rmse", root_mean_squared_error(values, estimates)),
            ("mae", mean_absolute_error(values, estimates)),
            ("r2", r2_score(values, estimates)),
        ];
        for options in averagings() {
            scores.extend([
                (
                    "precision",
                    precision_score_with_options(classes, predicted, options),
                ),
                (
                    "recall",
                    recall_score_with_options(classes, predicted, options),
                ),
                ("f1", f1_score_with_options(classes, predicted, options)),
            ]);
        }
        unwrap(scores)
    }

    /// Every metric with weights, in the same order.
    fn weighted(&self, weights: &Array1<f64>) -> Vec<(&'static str, f64)> {
        let weights = weights.view();
        let (classes, predicted) = (self.classes.view(), self.predicted_classes.view());
        let (labels, positive) = (self.labels.view(), self.positive_probabilities.view());
        let (values, estimates) = (self.values.view(), self.predicted_values.view());
        let probabilities = self.class_probabilities.view();
        let mut scores = vec![
            (
                "accuracy",
                accuracy_score_with_weights(classes, predicted, weights),
            ),
            (
                "log loss",
                binary_log_loss_with_weights(labels, positive, &1, weights),
            ),
            (
                "auc",
                roc_auc_score_with_weights(labels, positive, &1, weights),
            ),
            (
                "multiclass log loss",
                multiclass_log_loss_with_weights(classes, probabilities, &[0, 1, 2], weights),
            ),
            (
                "multiclass auc",
                roc_auc_score_ovr_with_weights(classes, probabilities, &[0, 1, 2], weights),
            ),
            (
                "mse",
                mean_squared_error_with_weights(values, estimates, weights),
            ),
            (
                "rmse",
                root_mean_squared_error_with_weights(values, estimates, weights),
            ),
            (
                "mae",
                mean_absolute_error_with_weights(values, estimates, weights),
            ),
            ("r2", r2_score_with_weights(values, estimates, weights)),
        ];
        for options in averagings() {
            scores.extend([
                (
                    "precision",
                    precision_score_with_weights(classes, predicted, weights, options),
                ),
                (
                    "recall",
                    recall_score_with_weights(classes, predicted, weights, options),
                ),
                (
                    "f1",
                    f1_score_with_weights(classes, predicted, weights, options),
                ),
            ]);
        }
        unwrap(scores)
    }
}

fn averagings() -> [ClassificationMetricOptions; 3] {
    [Averaging::Macro, Averaging::Weighted, Averaging::Micro]
        .map(|averaging| ClassificationMetricOptions::new().with_averaging(averaging))
}

fn unwrap(scores: Vec<(&'static str, Result<f64>)>) -> Vec<(&'static str, f64)> {
    scores
        .into_iter()
        .map(|(name, score)| (name, score.unwrap()))
        .collect()
}

fn weights() -> Array1<f64> {
    array![
        0.5, 2.25, 1.1, 0.75, 3.0, 1.6, 0.35, 2.7, 1.45, 0.9, 1.85, 0.6
    ]
}

fn assert_same(actual: &[(&str, f64)], expected: &[(&str, f64)]) {
    assert_eq!(actual.len(), expected.len());
    for ((name, left), (_name, right)) in actual.iter().zip(expected) {
        assert!((left - right).abs() < 1.0e-12, "{name}: {left} != {right}");
    }
}

#[test]
fn weighted_metrics_match_sklearn() {
    // References come from scikit-learn 1.10.0 with `sample_weight=weights()`.
    // The multiclass AUC is the mean of its binary scores for each class.
    let expected = [
        ("accuracy", 0.580_645_161_290_322_6),
        ("log loss", 0.552_937_373_182_792_6),
        ("auc", 0.788_018_827_556_696_7),
        ("multiclass log loss", 0.663_966_256_141_014_1),
        ("multiclass auc", 0.959_708_960_475_958_3),
        ("mse", 0.157_683_284_457_478_1),
        ("rmse", 0.397_093_546_229_950_8),
        ("mae", 0.341_642_228_739_003),
        ("r2", 0.974_239_972_144_349_8),
        ("macro precision", 0.502_829_654_782_116_6),
        ("macro recall", 0.500_711_156_625_135_1),
        ("macro f1", 0.501_166_003_443_907_8),
        ("weighted precision", 0.576_471_213_034_004),
        ("weighted recall", 0.580_645_161_290_322_6),
        ("weighted f1", 0.578_163_714_477_250_3),
        ("micro precision", 0.580_645_161_290_322_6),
        ("micro recall", 0.580_645_161_290_322_6),
        ("micro f1", 0.580_645_161_290_322_6),
    ];
    assert_same(&expected, &Outcomes::new().weighted(&weights()));
}

#[test]
fn unit_weights_change_nothing() {
    let outcomes = Outcomes::new();
    assert_eq!(outcomes.weighted(&Array1::ones(12)), outcomes.plain());
}

#[test]
fn only_relative_weights_matter() {
    let outcomes = Outcomes::new();
    assert_same(
        &outcomes.weighted(&(weights() * 1.0e-9)),
        &outcomes.weighted(&weights()),
    );
}

#[test]
fn integer_weights_match_repeated_rows() {
    // Zero counts leave rows out altogether.
    let counts = [1_u8, 2, 1, 3, 0, 1, 2, 1, 4, 1, 0, 1];
    let rows: Vec<usize> = counts
        .iter()
        .enumerate()
        .flat_map(|(row, &count)| std::iter::repeat_n(row, usize::from(count)))
        .collect();
    let outcomes = Outcomes::new();

    assert_same(
        &outcomes.weighted(&Array1::from_iter(counts.map(f64::from))),
        &outcomes.select(&rows).plain(),
    );
}

#[test]
fn confusion_matrix_and_report_hold_weights() {
    let outcomes = Outcomes::new();
    let (actual, predicted) = (outcomes.classes.view(), outcomes.predicted_classes.view());

    let matrix = confusion_matrix_with_weights(actual, predicted, weights().view()).unwrap();
    let expected = array![[1.25, 2.25, 0.0], [1.85, 7.4, 1.6], [0.0, 1.45, 1.25]];
    assert_eq!(matrix.classes(), [0, 1, 2]);
    for (cell, reference) in matrix.counts().iter().zip(&expected) {
        assert_abs_diff_eq!(*cell, *reference, epsilon = 1.0e-12);
    }
    assert_abs_diff_eq!(matrix.total(), 17.05, epsilon = 1.0e-12);
    assert_abs_diff_eq!(matrix.correct(), 9.9, epsilon = 1.0e-12);

    let report =
        classification_report_with_weights(actual, predicted, weights().view(), ZeroDivision::Zero)
            .unwrap();
    assert_abs_diff_eq!(report.entries()[0].support(), 3.5, epsilon = 1.0e-12);
    assert_abs_diff_eq!(report.entries()[0].recall(), 1.25 / 3.5, epsilon = 1.0e-12);
    assert_abs_diff_eq!(report.accuracy(), 9.9 / 17.05, epsilon = 1.0e-12);
}

#[test]
fn a_class_without_weight_is_treated_as_absent() {
    let actual = array!["a", "b", "c"];
    let predicted = array!["a", "b", "a"];
    let weights = array![1.0, 2.0, 0.0];

    let matrix =
        confusion_matrix_with_weights(actual.view(), predicted.view(), weights.view()).unwrap();
    assert_eq!(matrix.classes(), ["a", "b"]);
    assert_eq!(
        matrix.classes(),
        confusion_matrix(array!["a", "b"].view(), array!["a", "b"].view())
            .unwrap()
            .classes()
    );

    let labels = array![0, 1, 1];
    let scores = array![0.2, 0.9, 0.8];
    let only_positive = array![0.0, 1.0, 1.0];
    assert_eq!(
        roc_auc_score_with_weights(labels.view(), scores.view(), &1, only_positive.view()),
        Err(MlError::ExpectedBinaryTargets { class_count: 1 })
    );
}

#[test]
fn a_perfect_ranking_scores_exactly_one() {
    let labels = array![0, 0, 0, 1, 1, 1];
    let scores = array![0.1, 0.2, 0.3, 0.7, 0.8, 0.9];
    for scale in 1..200 {
        let weights = Array1::from_shape_fn(6, |row| {
            #[allow(clippy::cast_precision_loss)]
            let position = (row + 1) as f64;
            (f64::from(scale) * position).sin().abs() + 0.1
        });
        let auc =
            roc_auc_score_with_weights(labels.view(), scores.view(), &1, weights.view()).unwrap();
        assert!((1.0 - 1.0e-12..=1.0).contains(&auc), "{auc}");
    }
}

#[test]
fn rejects_unusable_weights() {
    let values = array![1.0, 2.0];
    let labels = array![0, 1];
    for (weights, error) in [
        (
            array![1.0],
            MlError::MismatchedSampleWeightCount {
                expected: 2,
                actual: 1,
            },
        ),
        (
            array![1.0, -1.0],
            MlError::InvalidSampleWeight {
                index: 1,
                value: -1.0,
            },
        ),
        (array![0.0, 0.0], MlError::InvalidTotalSampleWeight(0.0)),
    ] {
        let weights = weights.view();
        let options = ClassificationMetricOptions::new();
        let probabilities = array![[0.9, 0.1], [0.2, 0.8]];
        let probabilities = probabilities.view();
        let positive = array![0.1, 0.8];
        let (values, labels, positive) = (values.view(), labels.view(), positive.view());
        for result in [
            mean_squared_error_with_weights(values, values, weights),
            root_mean_squared_error_with_weights(values, values, weights),
            mean_absolute_error_with_weights(values, values, weights),
            r2_score_with_weights(values, values, weights),
            accuracy_score_with_weights(labels, labels, weights),
            precision_score_with_weights(labels, labels, weights, options),
            recall_score_with_weights(labels, labels, weights, options),
            f1_score_with_weights(labels, labels, weights, options),
            binary_log_loss_with_weights(labels, positive, &1, weights),
            roc_auc_score_with_weights(labels, positive, &1, weights),
            multiclass_log_loss_with_weights(labels, probabilities, &[0, 1], weights),
            roc_auc_score_ovr_with_weights(labels, probabilities, &[0, 1], weights),
        ] {
            assert_eq!(result.unwrap_err(), error);
        }
    }
}
