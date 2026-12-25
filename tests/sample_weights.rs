//! Integration tests for sample and class weights, across every estimator
//! that supports them.

use approx::assert_abs_diff_eq;
use machlearn::{
    AdaBoostClassifier, BernoulliNaiveBayes, ClassWeight, Dataset, DecisionTreeClassifier,
    DecisionTreeRegressor, ElasticNetRegression, GaussianNaiveBayes, GradientBoostingClassifier,
    GradientBoostingRegressor, LassoRegression, LinearRegression, LogisticRegression, MlError,
    MulticlassGradientBoostingClassifier, MulticlassLogisticRegression, MultinomialNaiveBayes,
    RandomForestClassifier, RandomForestRegressor, RidgeRegression, StratifiedKFold,
    cross_validate, sample_weights_by_class,
};
use ndarray::{Array1, Array2, ArrayView1, Axis, array, concatenate};

type Regression = Dataset<f64>;
type Classification = Dataset<usize>;
/// Fits a model with the given weights, or without any, and returns numbers
/// that characterize it.
type Fitter<Target> = Box<dyn Fn(&Dataset<Target>, Option<ArrayView1<'_, f64>>) -> Vec<f64>>;

fn records() -> Array2<f64> {
    array![
        [0.70, 0.74],
        [1.57, 0.78],
        [1.67, 3.26],
        [2.07, 1.69],
        [2.13, 1.02],
        [2.42, 2.36],
        [2.54, 2.42],
        [2.85, 2.59],
        [3.11, 3.65],
        [5.13, 0.60],
        [5.65, 1.49],
        [6.42, 1.14]
    ]
}

fn regression() -> Regression {
    let targets = array![1.3, 2.9, 0.4, 3.1, 3.8, 2.2, 2.7, 3.3, 1.9, 8.7, 8.1, 9.6];
    Dataset::new(records(), targets).unwrap()
}

fn binary() -> Classification {
    Dataset::new(records(), array![0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1]).unwrap()
}

fn multiclass() -> Classification {
    Dataset::new(records(), array![0, 0, 1, 0, 1, 1, 2, 1, 2, 2, 1, 1]).unwrap()
}

fn weights() -> Array1<f64> {
    array![
        0.5, 2.25, 1.1, 0.75, 3.0, 1.6, 0.35, 2.7, 1.45, 0.9, 1.85, 0.6
    ]
}

fn query() -> Array2<f64> {
    array![[1.0, 2.0], [2.5, 3.0], [4.6, 1.0], [6.0, 2.5]]
}

fn assert_close(name: &str, actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (left, right) in actual.iter().zip(expected) {
        assert!(
            (left - right).abs() <= tolerance,
            "{name}: {actual:?} differs from {expected:?}"
        );
    }
}

/// Fits with or without weights, then evaluates an expression on the model.
macro_rules! fitter {
    ($estimator:expr, |$model:ident| $summary:expr) => {
        Box::new(move |dataset, weights| {
            let $model = match weights {
                Some(weights) => $estimator.fit_weighted(dataset, weights).unwrap(),
                None => $estimator.fit(dataset).unwrap(),
            };
            $summary.into_iter().collect()
        })
    };
}

fn deterministic_regressors() -> Vec<(&'static str, Fitter<f64>)> {
    let predictions = |values: Array1<f64>| values.to_vec();
    vec![
        (
            "linear",
            fitter!(LinearRegression::new(), |model| predictions(
                model.predict(query().view()).unwrap()
            )),
        ),
        (
            "ridge",
            fitter!(RidgeRegression::new(1.5).unwrap(), |model| predictions(
                model.predict(query().view()).unwrap()
            )),
        ),
        (
            "lasso",
            fitter!(LassoRegression::new(0.2).unwrap(), |model| predictions(
                model.predict(query().view()).unwrap()
            )),
        ),
        (
            "elastic net",
            fitter!(ElasticNetRegression::new(0.3, 0.4).unwrap(), |model| {
                predictions(model.predict(query().view()).unwrap())
            }),
        ),
        (
            "tree regressor",
            fitter!(
                DecisionTreeRegressor::new().with_max_depth(Some(2)),
                |model| predictions(model.predict(query().view()).unwrap())
            ),
        ),
        (
            "boosted regressor",
            fitter!(
                GradientBoostingRegressor::new()
                    .with_n_estimators(15)
                    .unwrap()
                    .with_max_depth(Some(1)),
                |model| predictions(model.predict(query().view()).unwrap())
            ),
        ),
    ]
}

fn deterministic_binary_classifiers() -> Vec<(&'static str, Fitter<usize>)> {
    vec![
        (
            "logistic",
            fitter!(LogisticRegression::new(), |model| model
                .predict_probabilities(query().view())
                .unwrap()),
        ),
        (
            "tree classifier",
            fitter!(
                DecisionTreeClassifier::new().with_max_depth(Some(2)),
                |model| model.predict_probabilities(query().view()).unwrap()
            ),
        ),
        (
            "boosted classifier",
            fitter!(
                GradientBoostingClassifier::new()
                    .with_n_estimators(15)
                    .unwrap()
                    .with_max_depth(Some(2)),
                |model| model.predict_probabilities(query().view()).unwrap()
            ),
        ),
        (
            "adaboost",
            fitter!(
                AdaBoostClassifier::new().with_n_estimators(8).unwrap(),
                |model| model.decision_function(query().view()).unwrap()
            ),
        ),
    ]
}

fn deterministic_multiclass_classifiers() -> Vec<(&'static str, Fitter<usize>)> {
    vec![
        (
            "multiclass logistic",
            fitter!(MulticlassLogisticRegression::new(), |model| model
                .predict_probabilities(query().view())
                .unwrap()),
        ),
        (
            "gaussian naive bayes",
            fitter!(GaussianNaiveBayes::new(), |model| model
                .predict_probabilities(query().view())
                .unwrap()),
        ),
        (
            "multinomial naive bayes",
            fitter!(MultinomialNaiveBayes::new(), |model| model
                .predict_probabilities(query().view())
                .unwrap()),
        ),
        (
            "bernoulli naive bayes",
            fitter!(
                BernoulliNaiveBayes::new().with_binarize(Some(2.0)),
                |model| model.predict_probabilities(query().view()).unwrap()
            ),
        ),
        (
            "multiclass boosted classifier",
            fitter!(
                MulticlassGradientBoostingClassifier::new()
                    .with_n_estimators(15)
                    .unwrap()
                    .with_max_depth(Some(2)),
                |model| model.predict_probabilities(query().view()).unwrap()
            ),
        ),
    ]
}

fn forest_regressor() -> Fitter<f64> {
    fitter!(
        RandomForestRegressor::new().with_n_estimators(20).unwrap(),
        |model| model.predict(query().view()).unwrap()
    )
}

fn forest_classifier() -> Fitter<usize> {
    fitter!(
        RandomForestClassifier::new().with_n_estimators(20).unwrap(),
        |model| model.predict_probabilities(query().view()).unwrap()
    )
}

/// Calls `check` with every estimator and a dataset it can be trained on.
fn for_every_estimator(
    regressor_check: impl Fn(&str, &Regression, &Fitter<f64>),
    classifier_check: impl Fn(&str, &Classification, &Fitter<usize>),
) {
    for (name, fitter) in deterministic_regressors() {
        regressor_check(name, &regression(), &fitter);
    }
    regressor_check("forest regressor", &regression(), &forest_regressor());
    for (name, fitter) in deterministic_binary_classifiers() {
        classifier_check(name, &binary(), &fitter);
    }
    classifier_check("forest classifier", &binary(), &forest_classifier());
    for (name, fitter) in deterministic_multiclass_classifiers() {
        classifier_check(name, &multiclass(), &fitter);
    }
}

fn repeat_rows<Target: Clone>(dataset: &Dataset<Target>, counts: &[usize]) -> Dataset<Target> {
    let rows: Vec<usize> = counts
        .iter()
        .enumerate()
        .flat_map(|(row, &count)| std::iter::repeat_n(row, count))
        .collect();
    Dataset::new(
        dataset.records().select(Axis(0), &rows),
        dataset.targets().select(Axis(0), &rows),
    )
    .unwrap()
}

#[test]
fn unit_weights_change_nothing() {
    fn check<Target>(name: &str, dataset: &Dataset<Target>, fit: &Fitter<Target>) {
        let ones = Array1::ones(dataset.n_samples());
        assert_eq!(
            fit(dataset, Some(ones.view())),
            fit(dataset, None),
            "{name}"
        );
    }
    for_every_estimator(check, check);
}

#[test]
fn integer_weights_match_repeated_rows() {
    // Forests are left out: they draw as many rows as the dataset has, so
    // repeating rows also makes every bootstrap sample larger.
    let counts = [1, 2, 1, 3, 1, 1, 2, 1, 4, 1, 2, 1];
    let as_weights = Array1::from_iter(counts.iter().map(|&count| f64::from(count)));
    let counts: Vec<usize> = counts
        .iter()
        .map(|&count| usize::try_from(count).unwrap())
        .collect();

    for (name, fit) in deterministic_regressors() {
        let weighted = fit(&regression(), Some(as_weights.view()));
        let repeated = fit(&repeat_rows(&regression(), &counts), None);
        assert_close(name, &weighted, &repeated, 1.0e-7);
    }
    for (name, fit) in deterministic_binary_classifiers() {
        let weighted = fit(&binary(), Some(as_weights.view()));
        let repeated = fit(&repeat_rows(&binary(), &counts), None);
        assert_close(name, &weighted, &repeated, 1.0e-7);
    }
    for (name, fit) in deterministic_multiclass_classifiers() {
        let weighted = fit(&multiclass(), Some(as_weights.view()));
        let repeated = fit(&repeat_rows(&multiclass(), &counts), None);
        assert_close(name, &weighted, &repeated, 1.0e-7);
    }
}

#[test]
fn zero_weights_match_absent_rows() {
    fn check<Target: Clone>(name: &str, dataset: &Dataset<Target>, fit: &Fitter<Target>) {
        let mut weights = weights();
        weights[3] = 0.0;
        weights[7] = 0.0;
        let kept: Vec<usize> = (0..12).filter(|row| ![3, 7].contains(row)).collect();
        let remaining = Dataset::new(
            dataset.records().select(Axis(0), &kept),
            dataset.targets().select(Axis(0), &kept),
        )
        .unwrap();
        let remaining_weights = weights.select(Axis(0), &kept);

        assert_eq!(
            fit(dataset, Some(weights.view())),
            fit(&remaining, Some(remaining_weights.view())),
            "{name}"
        );
    }
    for_every_estimator(check, check);
}

#[test]
fn only_relative_weights_matter_without_a_penalty() {
    let scaled = weights() * 1.0e-9;
    let penalized = [
        "ridge",
        "logistic",
        "multiclass logistic",
        "multinomial naive bayes",
        "bernoulli naive bayes",
    ];
    let check_scale = |name: &str, small: &[f64], original: &[f64]| {
        if !penalized.contains(&name) {
            assert_close(name, small, original, 1.0e-7);
        }
    };
    for_every_estimator(
        |name, dataset, fit| {
            check_scale(
                name,
                &fit(dataset, Some(scaled.view())),
                &fit(dataset, Some(weights().view())),
            );
        },
        |name, dataset, fit| {
            check_scale(
                name,
                &fit(dataset, Some(scaled.view())),
                &fit(dataset, Some(weights().view())),
            );
        },
    );
}

#[test]
fn weighted_linear_models_match_sklearn() {
    // References for this file come from scikit-learn 1.10.0, passing
    // `sample_weight=weights()` to `fit`. Tree-based references do not vary
    // with `random_state`, so none depends on how tied splits are resolved.
    let parameters =
        |intercept: f64, coefficients: &Array1<f64>| [intercept, coefficients[0], coefficients[1]];
    let dataset = regression();
    let weights = weights();

    let ols = LinearRegression::new()
        .fit_weighted(&dataset, weights.view())
        .unwrap();
    assert_close(
        "linear",
        &parameters(ols.intercept(), ols.coefficients()),
        &[1.644_404_546_1, 1.464_559_297_5, -1.117_437_430_8],
        1.0e-9,
    );
    let through_origin = LinearRegression::new()
        .with_intercept(false)
        .fit_weighted(&dataset, weights.view())
        .unwrap();
    assert_close(
        "linear without intercept",
        &parameters(through_origin.intercept(), through_origin.coefficients()),
        &[0.0, 1.729_377_745_5, -0.737_852_781_3],
        1.0e-9,
    );
    let ridge = RidgeRegression::new(1.5)
        .unwrap()
        .fit_weighted(&dataset, weights.view())
        .unwrap();
    assert_close(
        "ridge",
        &parameters(ridge.intercept(), ridge.coefficients()),
        &[1.636_806_038_9, 1.410_261_860_0, -1.026_258_438_8],
        1.0e-9,
    );
    let lasso = LassoRegression::new(0.2)
        .unwrap()
        .with_tolerance(1.0e-12)
        .unwrap()
        .fit_weighted(&dataset, weights.view())
        .unwrap();
    assert_close(
        "lasso",
        &parameters(lasso.intercept(), lasso.coefficients()),
        &[1.521_182_802_8, 1.379_109_102_7, -0.912_606_700_2],
        1.0e-8,
    );
    let elastic_net = ElasticNetRegression::new(0.3, 0.4)
        .unwrap()
        .with_tolerance(1.0e-12)
        .unwrap()
        .fit_weighted(&dataset, weights.view())
        .unwrap();
    assert_close(
        "elastic net",
        &parameters(elastic_net.intercept(), elastic_net.coefficients()),
        &[1.596_534_019_2, 1.309_385_194_6, -0.842_442_229_0],
        1.0e-8,
    );
}

#[test]
fn weighted_logistic_regression_matches_sklearn() {
    for (class_weight, expected) in [
        (
            ClassWeight::Uniform,
            [-1.800_081_047_7, 0.366_876_577_9, 1.078_574_207_0],
        ),
        (
            ClassWeight::Balanced,
            [-2.845_175_540_4, 0.380_656_427_3, 1.177_806_945_7],
        ),
    ] {
        let model = LogisticRegression::new()
            .with_class_weight(class_weight)
            .fit_weighted(&binary(), weights().view())
            .unwrap();
        let coefficients = model.coefficients();
        assert_close(
            "logistic",
            &[model.intercept(), coefficients[0], coefficients[1]],
            &expected,
            1.0e-6,
        );
    }
}

#[test]
fn weighted_trees_match_sklearn() {
    let model = DecisionTreeRegressor::new()
        .with_max_depth(Some(2))
        .fit_weighted(&regression(), weights().view())
        .unwrap();
    assert_close(
        "tree regressor",
        &model.predict(query().view()).unwrap().to_vec(),
        &[
            3.073_991_031_4,
            1.252_941_176_5,
            8.296_363_636_4,
            8.296_363_636_4,
        ],
        1.0e-9,
    );
    assert_close(
        "tree regressor importances",
        &model.feature_importances().to_vec(),
        &[0.929_849_986_8, 0.070_150_013_2],
        1.0e-9,
    );

    // scikit-learn's trees balance classes by row count even when sample
    // weights are given, unlike its logistic regression. This crate always
    // balances by weight, so the balanced reference passes weights that were
    // balanced beforehand.
    for (class_weight, probabilities, importances) in [
        (
            ClassWeight::Uniform,
            [0.594_594_594_6, 0.969_696_969_7],
            [0.084_942_139_0, 0.915_057_861_0],
        ),
        (
            ClassWeight::Balanced,
            [0.361_591_695_5, 0.925_136_944_6],
            [0.167_510_843_2, 0.832_489_156_8],
        ),
    ] {
        let model = DecisionTreeClassifier::new()
            .with_max_depth(Some(2))
            .with_class_weight(class_weight)
            .fit_weighted(&binary(), weights().view())
            .unwrap();
        let positive = model.predict_probabilities(query().view()).unwrap();
        assert_close(
            "tree classifier",
            &positive.column(1).to_vec()[..2],
            &probabilities,
            1.0e-9,
        );
        assert_close(
            "tree classifier importances",
            &model.feature_importances().to_vec(),
            &importances,
            1.0e-9,
        );
    }
}

#[test]
fn weighted_boosting_matches_sklearn() {
    let boosted = GradientBoostingRegressor::new()
        .with_n_estimators(15)
        .unwrap()
        .with_max_depth(Some(1))
        .fit_weighted(&regression(), weights().view())
        .unwrap();
    assert_close(
        "boosted regressor",
        &boosted.predict(query().view()).unwrap().to_vec(),
        &[
            3.087_492_183_8,
            2.680_655_196_5,
            7.398_146_686_4,
            7.398_146_686_4,
        ],
        1.0e-8,
    );

    let boosted = GradientBoostingClassifier::new()
        .with_n_estimators(15)
        .unwrap()
        .with_max_depth(Some(2))
        .fit_weighted(&binary(), weights().view())
        .unwrap();
    assert_close(
        "boosted classifier",
        &boosted
            .predict_positive_probabilities(query().view())
            .unwrap()
            .to_vec(),
        &[
            0.721_113_169_8,
            0.911_802_697_2,
            0.894_264_970_3,
            0.894_264_970_3,
        ],
        1.0e-8,
    );

    let adaboost = AdaBoostClassifier::new()
        .with_n_estimators(8)
        .unwrap()
        .fit_weighted(&binary(), weights().view())
        .unwrap();
    assert_close(
        "adaboost",
        &adaboost.decision_function(query().view()).unwrap().to_vec(),
        &[
            -0.175_318_629_6,
            1.272_876_986_5,
            1.014_625_016_7,
            0.287_502_003_2,
        ],
        1.0e-8,
    );

    let boosted = MulticlassGradientBoostingClassifier::new()
        .with_n_estimators(15)
        .unwrap()
        .with_max_depth(Some(2))
        .fit_weighted(&multiclass(), weights().view())
        .unwrap();
    let expected = [
        [0.586_237_272_9, 0.387_353_896_7, 0.026_408_830_4],
        [0.044_849_868_5, 0.799_731_260_9, 0.155_418_870_6],
        [0.039_932_101_0, 0.914_323_851_2, 0.045_744_047_8],
        [0.050_052_903_6, 0.892_508_117_4, 0.057_438_979_0],
    ];
    assert_close(
        "multiclass boosted classifier",
        &boosted
            .predict_probabilities(query().view())
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        expected.as_flattened(),
        1.0e-8,
    );
}

#[test]
fn weighted_naive_bayes_matches_sklearn() {
    for (name, expected) in [
        (
            "gaussian naive bayes",
            [
                [0.058_980_663_308, 0.926_182_183_260, 0.014_837_153_432],
                [0.000_000_169_043, 0.786_769_325_130, 0.213_230_505_827],
                [0.000_000_000_002, 0.795_302_408_023, 0.204_697_591_975],
                [0.0, 0.882_409_012_447, 0.117_590_987_553],
            ],
        ),
        (
            "multinomial naive bayes",
            [
                [0.214_578_230_343, 0.617_159_183_155, 0.168_262_586_502],
                [0.214_755_899_362, 0.616_915_279_774, 0.168_328_820_864],
                [0.191_745_626_558, 0.664_297_083_517, 0.143_957_289_924],
                [0.195_733_572_644, 0.656_331_369_609, 0.147_935_057_748],
            ],
        ),
        (
            "bernoulli naive bayes",
            [
                [0.635_007_002_607, 0.289_464_000_485, 0.075_528_996_908],
                [0.033_805_611_735, 0.754_779_343_791, 0.211_415_044_474],
                [0.144_022_337_342, 0.720_158_827_858, 0.135_818_834_800],
                [0.033_805_611_735, 0.754_779_343_791, 0.211_415_044_474],
            ],
        ),
    ] {
        let (_name, fit) = deterministic_multiclass_classifiers()
            .into_iter()
            .find(|(candidate, _fit)| *candidate == name)
            .unwrap();
        // scikit-learn bases Gaussian variance smoothing on the unweighted
        // variance, which moves results by about the smoothing factor, 1e-9.
        assert_close(
            name,
            &fit(&multiclass(), Some(weights().view())),
            expected.as_flattened(),
            1.0e-8,
        );
    }
}

#[test]
fn balancing_matches_equivalent_sample_weights() {
    // Class 0 has five rows and class 1 has seven, out of twelve.
    let dataset = binary();
    let by_hand = sample_weights_by_class(dataset.targets(), |&label| {
        12.0 / (2.0 * if label == 0 { 5.0 } else { 7.0 })
    });

    macro_rules! check {
        ($($estimator:expr),+ $(,)?) => {$(
            let balanced = $estimator
                .with_class_weight(ClassWeight::Balanced)
                .fit(&dataset)
                .unwrap()
                .predict_probabilities(query().view())
                .unwrap();
            let weighted = $estimator
                .fit_weighted(&dataset, by_hand.view())
                .unwrap()
                .predict_probabilities(query().view())
                .unwrap();
            assert_abs_diff_eq!(
                (balanced - weighted).mapv(f64::abs).sum(),
                0.0,
                epsilon = 1.0e-9
            );
        )+};
    }
    check!(
        LogisticRegression::new(),
        DecisionTreeClassifier::new().with_max_depth(Some(2)),
        RandomForestClassifier::new().with_n_estimators(20).unwrap(),
        GradientBoostingClassifier::new().with_max_depth(Some(2)),
        AdaBoostClassifier::new().with_n_estimators(8).unwrap(),
    );
}

#[test]
fn balancing_recovers_a_rare_class_in_cross_validation() {
    // Two overlapping groups on a line; one is ten times as common.
    let spread = |center: f64, count: usize| {
        #[allow(clippy::cast_precision_loss)]
        Array2::from_shape_fn((count, 1), |(row, _)| {
            center + 4.0 * (row as f64 + 0.5) / count as f64 - 2.0
        })
    };
    let records = concatenate![Axis(0), spread(0.0, 200), spread(1.5, 20)];
    let targets = Array1::from_shape_fn(220, |row| usize::from(row >= 200));
    let dataset = Dataset::new(records, targets).unwrap();
    let folds = StratifiedKFold::new(4)
        .unwrap()
        .split(&dataset.targets().to_vec())
        .unwrap();
    let recall = |estimator: LogisticRegression| {
        cross_validate(&estimator, &dataset, &folds, |actual, predicted| {
            let rare = actual.iter().filter(|&&label| label == 1).count();
            let found = actual
                .iter()
                .zip(predicted)
                .filter(|&(&label, &prediction)| label == 1 && prediction == 1)
                .count();
            #[allow(clippy::cast_precision_loss)]
            Ok(found as f64 / rare as f64)
        })
        .unwrap()
        .mean()
    };

    let uniform = recall(LogisticRegression::new());
    let balanced = recall(LogisticRegression::new().with_class_weight(ClassWeight::Balanced));

    assert!(uniform < 0.3, "{uniform}");
    assert!(balanced > 0.6, "{balanced}");
}

#[test]
fn weights_are_validated_and_can_remove_a_class() {
    let dataset = binary();
    let estimator = LogisticRegression::new();

    assert_eq!(
        estimator
            .fit_weighted(&dataset, array![1.0].view())
            .unwrap_err(),
        MlError::MismatchedSampleWeightCount {
            expected: 12,
            actual: 1,
        }
    );
    let mut negative = weights();
    negative[4] = -0.5;
    assert_eq!(
        estimator
            .fit_weighted(&dataset, negative.view())
            .unwrap_err(),
        MlError::InvalidSampleWeight {
            index: 4,
            value: -0.5,
        }
    );
    let only_class_one = dataset
        .targets()
        .mapv(|label| if label == 1 { 1.0 } else { 0.0 });
    assert_eq!(
        estimator
            .fit_weighted(&dataset, only_class_one.view())
            .unwrap_err(),
        MlError::ExpectedBinaryTargets { class_count: 1 }
    );
}

#[cfg(feature = "serde")]
#[test]
fn estimators_saved_without_a_class_weight_still_load() {
    let json = r#"{"alpha":1.0,"fit_intercept":true,"max_iterations":100,"tolerance":1e-10}"#;

    let restored: LogisticRegression = serde_json::from_str(json).unwrap();

    assert_eq!(restored.class_weight(), ClassWeight::Uniform);
}
