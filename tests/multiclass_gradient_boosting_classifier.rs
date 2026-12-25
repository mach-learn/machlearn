//! Integration tests for the gradient-boosted decision-tree multiclass
//! classifier.

use approx::assert_abs_diff_eq;
use machlearn::{
    Dataset, MlError, MulticlassGradientBoostingClassifier, StratifiedKFold, accuracy_score,
    cross_validate,
};
use ndarray::{Array2, array};

fn separated_dataset() -> Dataset<&'static str> {
    Dataset::new(
        array![
            [0.0],
            [0.5],
            [1.0],
            [1.5],
            [5.0],
            [5.5],
            [6.0],
            [6.5],
            [10.0],
            [10.5],
            [11.0],
            [11.5]
        ],
        array![
            "low", "low", "low", "low", "mid", "mid", "mid", "mid", "top", "top", "top", "top"
        ],
    )
    .unwrap()
}

fn assert_close(actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.dim(), expected.dim());
    for (left, right) in actual.iter().zip(expected) {
        assert_abs_diff_eq!(left, right, epsilon = 1.0e-9);
    }
}

#[test]
fn matches_sklearn_gradient_boosting_classifier() {
    // Reference values from `sklearn.ensemble.GradientBoostingClassifier(
    // n_estimators=15, max_depth=2)`, version
    // 1.10.0. The data has overlapping, unequally sized classes and no tied
    // splits: scikit-learn returns the same scores for every `random_state`.
    let dataset = Dataset::new(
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
        ],
        array![0, 0, 1, 0, 1, 1, 2, 1, 2, 2, 1, 1],
    )
    .unwrap();
    let model = MulticlassGradientBoostingClassifier::new()
        .with_n_estimators(15)
        .unwrap()
        .with_max_depth(Some(2))
        .fit(&dataset)
        .unwrap();
    let query = array![[1.0, 2.0], [2.5, 3.0], [4.6, 1.0], [6.0, 2.5]];

    let scores = model.decision_function(query.view()).unwrap();
    let expected_scores = array![
        [1.723_991_283_6, 0.701_147_549_8, -1.124_865_426_1],
        [-1.394_045_205_7, 1.083_017_303_9, 0.698_860_339_4],
        [-1.401_981_508_9, 1.118_427_568_0, 0.336_267_064_9],
        [-1.394_045_205_7, 0.681_177_897_5, -0.896_062_033_6]
    ];
    assert_close(&scores, &expected_scores);

    let probabilities = model.predict_probabilities(query.view()).unwrap();
    let expected_probabilities = array![
        [0.705_476_603_1, 0.253_668_900_0, 0.040_854_496_9],
        [0.047_585_785_3, 0.566_567_710_5, 0.385_846_504_3],
        [0.052_298_367_8, 0.650_261_271_8, 0.297_440_360_4],
        [0.094_235_403_6, 0.750_709_716_7, 0.155_054_879_7]
    ];
    assert_close(&probabilities, &expected_probabilities);

    assert_eq!(model.predict(query.view()).unwrap(), array![0, 1, 1, 1]);
}

#[test]
fn predicts_separated_classes_with_normalized_probabilities() {
    let model = MulticlassGradientBoostingClassifier::new()
        .fit(&separated_dataset())
        .unwrap();
    let query = array![[-3.0], [5.7], [20.0]];

    assert_eq!(
        model.predict(query.view()).unwrap(),
        array!["low", "mid", "top"]
    );
    let probabilities = model.predict_probabilities(query.view()).unwrap();
    for (row_index, row) in probabilities.rows().into_iter().enumerate() {
        assert_abs_diff_eq!(row.sum(), 1.0, epsilon = 1.0e-12);
        assert!(row[row_index] > 0.99);
    }
}

#[test]
fn stays_finite_when_every_row_is_fitted_perfectly() {
    // Probabilities saturate at zero and one, driving Hessians toward zero.
    let model = MulticlassGradientBoostingClassifier::new()
        .with_n_estimators(500)
        .unwrap()
        .with_learning_rate(1.0)
        .unwrap()
        .fit(&separated_dataset())
        .unwrap();

    let probabilities = model
        .predict_probabilities(separated_dataset().records())
        .unwrap();

    assert!(probabilities.iter().all(|value| value.is_finite()));
}

#[test]
fn constant_features_predict_class_frequencies() {
    let dataset = Dataset::new(Array2::zeros((6, 1)), array![2_u8, 0, 1, 1, 0, 1]).unwrap();
    let model = MulticlassGradientBoostingClassifier::new()
        .fit(&dataset)
        .unwrap();

    let probabilities = model.predict_probabilities(array![[0.0]].view()).unwrap();

    let expected = array![[1.0 / 3.0, 0.5, 1.0 / 6.0]];
    assert_close(&probabilities, &expected);
    assert_eq!(model.predict(array![[0.0]].view()).unwrap(), array![1]);
}

#[test]
fn exposes_the_fitted_structure() {
    let model = MulticlassGradientBoostingClassifier::new()
        .with_n_estimators(7)
        .unwrap()
        .with_learning_rate(0.2)
        .unwrap()
        .fit(&separated_dataset())
        .unwrap();

    assert_eq!(model.classes(), &["low", "mid", "top"]);
    assert_eq!(model.n_classes(), 3);
    assert_eq!(model.n_features(), 1);
    assert_eq!(model.n_estimators(), 7);
    assert_abs_diff_eq!(model.learning_rate(), 0.2);
}

#[test]
fn rejects_fewer_than_three_classes() {
    for (targets, class_count) in [(array![0, 0, 0], 1), (array![0, 1, 0], 2)] {
        let dataset = Dataset::new(array![[0.0], [1.0], [2.0]], targets).unwrap();
        assert_eq!(
            MulticlassGradientBoostingClassifier::new()
                .fit(&dataset)
                .unwrap_err(),
            MlError::ExpectedMulticlassTargets { class_count }
        );
    }
}

#[test]
fn exposes_configuration_and_validates_parameters() {
    let default = MulticlassGradientBoostingClassifier::default();
    assert_eq!(default, MulticlassGradientBoostingClassifier::new());
    assert_eq!(default.n_estimators(), 100);
    assert_abs_diff_eq!(default.learning_rate(), 0.1);
    assert_eq!(default.max_depth(), Some(3));
    assert_eq!(default.min_samples_split(), 2);
    assert_eq!(default.min_samples_leaf(), 1);

    assert_eq!(
        default.with_n_estimators(0).unwrap_err(),
        MlError::InvalidEstimatorCount(0)
    );
    assert_eq!(
        default.with_learning_rate(-1.0).unwrap_err(),
        MlError::InvalidLearningRate(-1.0)
    );
    assert_eq!(
        default.with_min_samples_split(1).unwrap_err(),
        MlError::InvalidMinSamplesSplit(1)
    );
    assert_eq!(
        default.with_min_samples_leaf(0).unwrap_err(),
        MlError::InvalidMinSamplesLeaf(0)
    );
}

#[test]
fn validates_prediction_features() {
    let model = MulticlassGradientBoostingClassifier::new()
        .with_n_estimators(5)
        .unwrap()
        .fit(&separated_dataset())
        .unwrap();

    assert_eq!(
        model.predict(array![[1.0, 2.0]].view()).unwrap_err(),
        MlError::MismatchedFeatureCount {
            expected: 1,
            actual: 2,
        }
    );
    assert_eq!(
        model.predict(array![[f64::NAN]].view()).unwrap_err(),
        MlError::NonFiniteFeature { row: 0, column: 0 }
    );
}

#[test]
fn composes_with_stratified_cross_validation() {
    let data = separated_dataset();
    let labels = data.targets().to_vec();
    let folds = StratifiedKFold::new(4).unwrap().split(&labels).unwrap();

    let scores = cross_validate(
        &MulticlassGradientBoostingClassifier::new()
            .with_n_estimators(10)
            .unwrap(),
        &data,
        &folds,
        accuracy_score,
    )
    .unwrap();

    assert_eq!(scores.scores(), &[1.0, 1.0, 1.0, 1.0]);
}

#[cfg(feature = "serde")]
#[test]
fn estimator_and_fitted_model_round_trip_through_serde() {
    let estimator = MulticlassGradientBoostingClassifier::new()
        .with_n_estimators(5)
        .unwrap();
    let model = estimator.fit(&separated_dataset()).unwrap();

    let estimator_json = serde_json::to_string(&estimator).unwrap();
    let model_json = serde_json::to_string(&model).unwrap();
    let restored_estimator: MulticlassGradientBoostingClassifier =
        serde_json::from_str(&estimator_json).unwrap();
    let restored_model: machlearn::FittedMulticlassGradientBoostingClassifier<String> =
        serde_json::from_str(&model_json).unwrap();

    assert_eq!(estimator, restored_estimator);
    assert_eq!(model.classes(), restored_model.classes());
    let records = array![[0.2], [5.7], [11.2]];
    assert_close(
        &model.predict_probabilities(records.view()).unwrap(),
        &restored_model
            .predict_probabilities(records.view())
            .unwrap(),
    );
}
