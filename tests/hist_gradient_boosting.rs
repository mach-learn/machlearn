//! Histogram-based gradient boosting, checked against scikit-learn.

use machlearn::{
    ClassWeight, Dataset, EarlyStopping, FitWeighted, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, MlError, Predict,
};
use ndarray::{Array1, Array2, array};

const NAN: f64 = f64::NAN;

/// 120 rows with missing values in two features, and a signal that depends on
/// which values are missing.
fn reference_data() -> (Array2<f64>, Array1<f64>) {
    let mut records = Array2::from_shape_fn((120, 3), |(row, column)| {
        let (factor, modulus) = [(37, 101), (53, 17), (29, 23)][column];
        f64::from(u16::try_from(row * factor % modulus).unwrap())
    });
    let mut signal = Array1::from_shape_fn(120, |row| {
        records[[row, 0]] / 10.0 + records[[row, 1]] / 4.0 - records[[row, 2]] / 8.0
    });
    for row in 0..120 {
        if row % 5 == 0 {
            records[[row, 0]] = NAN;
            signal[row] += 6.0;
        }
        if row % 7 == 0 {
            records[[row, 1]] = NAN;
        }
    }
    (records, signal)
}

fn queries() -> Array2<f64> {
    array![
        [10.0, 3.0, 5.0],
        [90.0, 12.0, 20.0],
        [NAN, 8.0, 11.0],
        [50.0, NAN, 2.0],
        [NAN, NAN, NAN],
    ]
}

fn assert_close<D: ndarray::Dimension>(
    actual: &ndarray::Array<f64, D>,
    expected: &ndarray::Array<f64, D>,
) {
    assert_eq!(actual.shape(), expected.shape());
    for (actual, expected) in actual.iter().zip(expected) {
        // scikit-learn sums gradients in single precision.
        approx::assert_abs_diff_eq!(actual, expected, epsilon = 1e-7);
    }
}

// The expected values of the next three tests come from scikit-learn 1.10.0,
// with `max_iter=5`, `max_leaf_nodes=4`, `min_samples_leaf=15`, and
// `early_stopping=False`.

#[test]
fn regression_matches_scikit_learn() {
    let (records, signal) = reference_data();

    let model = HistGradientBoostingRegressor::new()
        .with_max_iterations(5)
        .unwrap()
        .with_max_leaf_nodes(4)
        .unwrap()
        .with_min_samples_leaf(15)
        .unwrap()
        .fit_with_missing(records.view(), signal.view())
        .unwrap();

    assert_close(
        &model.predict(queries().view()).unwrap(),
        &array![
            4.794_107_187_2,
            8.078_757_053_1,
            8.403_506_311,
            6.072_449_151,
            8.403_506_311
        ],
    );
    assert_eq!(model.n_iterations(), 5);
    assert_eq!(model.n_leaves(), 20);
    assert_eq!(model.training_losses().len(), 6);
    assert_eq!(model.validation_losses(), [0.0; 0]);
}

fn small_classifier() -> HistGradientBoostingClassifier {
    HistGradientBoostingClassifier::new()
        .with_max_iterations(5)
        .unwrap()
        .with_max_leaf_nodes(4)
        .unwrap()
        .with_min_samples_leaf(15)
        .unwrap()
}

#[test]
fn binary_classification_matches_scikit_learn() {
    let (records, signal) = reference_data();
    let targets = signal.mapv(|value| u8::from(value > 5.0));

    let model = small_classifier()
        .fit_with_missing(records.view(), targets.view())
        .unwrap();

    assert_close(
        &model.predict_probabilities(queries().view()).unwrap(),
        &array![
            [0.629_952_397_8, 0.370_047_602_2],
            [0.223_937_625_7, 0.776_062_374_3],
            [0.223_937_625_7, 0.776_062_374_3],
            [0.346_232_243_3, 0.653_767_756_7],
            [0.223_937_625_7, 0.776_062_374_3],
        ],
    );
    assert_eq!(
        model.predict(queries().view()).unwrap(),
        array![0, 1, 1, 1, 1]
    );
}

#[test]
fn multiclass_classification_matches_scikit_learn() {
    let (records, signal) = reference_data();
    let targets = signal.mapv(|value| usize::from(value >= 3.5) + usize::from(value >= 6.5));

    let model = small_classifier()
        .fit_with_missing(records.view(), targets.view())
        .unwrap();

    assert_close(
        &model.predict_probabilities(queries().view()).unwrap(),
        &array![
            [0.686_529_388_8, 0.118_134_875_6, 0.195_335_735_6],
            [0.112_569_622_7, 0.092_600_284_9, 0.794_830_092_5],
            [0.103_181_669, 0.093_579_885_3, 0.803_238_445_7],
            [0.204_843_816_4, 0.386_263_300_9, 0.408_892_882_7],
            [0.119_580_520_1, 0.108_452_707_3, 0.771_966_772_5],
        ],
    );
    assert_eq!(model.classes(), [0, 1, 2]);
    assert_eq!(model.n_leaves(), 60);
}

#[test]
fn learns_which_side_missing_values_belong_to() {
    // Missing values behave like the large values here, so a split at 2.5 has
    // to send them right.
    let records = array![[1.0], [2.0], [3.0], [4.0], [NAN], [NAN]];
    let targets = array![0.0, 0.0, 1.0, 1.0, 1.0, 1.0];

    let model = HistGradientBoostingRegressor::new()
        .with_max_leaf_nodes(2)
        .unwrap()
        .with_min_samples_leaf(1)
        .unwrap()
        .fit_with_missing(records.view(), targets.view())
        .unwrap();

    let predictions = model.predict(array![[2.4], [2.6], [NAN]].view()).unwrap();
    assert!(predictions[0] < 0.01);
    assert!(predictions[1] > 0.99);
    assert!(predictions[2] > 0.99);
}

#[test]
fn unseen_missing_values_follow_the_larger_child() {
    let records = array![[1.0], [2.0], [3.0], [4.0], [5.0]];
    let targets = array![0.0, 1.0, 1.0, 1.0, 1.0];

    let model = HistGradientBoostingRegressor::new()
        .with_min_samples_leaf(1)
        .unwrap()
        .with_max_leaf_nodes(2)
        .unwrap()
        .fit_with_missing(records.view(), targets.view())
        .unwrap();

    let predictions = model.predict(array![[NAN], [5.0]].view()).unwrap();
    assert!((predictions[0] - predictions[1]).abs() < 1e-12);
}

#[test]
fn too_few_rows_for_a_split_give_the_mean() {
    let dataset = Dataset::new(array![[1.0], [2.0], [3.0]], array![1.0, 2.0, 6.0]).unwrap();

    let model = HistGradientBoostingRegressor::new().fit(&dataset).unwrap();

    let predictions = model.predict(array![[10.0]].view()).unwrap();
    assert!((predictions[0] - 3.0).abs() < 1e-12);
}

#[test]
fn depth_one_trees_have_two_leaves() {
    let (records, signal) = reference_data();

    let model = HistGradientBoostingRegressor::new()
        .with_max_iterations(7)
        .unwrap()
        .with_max_depth(Some(1))
        .with_min_samples_leaf(1)
        .unwrap()
        .fit_with_missing(records.view(), signal.view())
        .unwrap();

    assert_eq!(model.n_leaves(), 14);
}

#[test]
fn early_stopping_ends_before_the_iteration_limit() {
    let (records, signal) = reference_data();
    // Noise that no feature explains.
    let targets = Array1::from_shape_fn(120, |row| {
        signal[row] + f64::from(u8::try_from(row * 71 % 13).unwrap())
    });
    let estimator = HistGradientBoostingRegressor::new()
        .with_max_iterations(1000)
        .unwrap()
        .with_min_samples_leaf(2)
        .unwrap()
        .with_early_stopping(Some(
            EarlyStopping::new()
                .with_validation_fraction(0.25)
                .unwrap()
                .with_patience(3)
                .unwrap(),
        ))
        .with_seed(4);

    let model = estimator
        .fit_with_missing(records.view(), targets.view())
        .unwrap();

    let losses = model.validation_losses();
    assert!(model.n_iterations() < 1000);
    assert_eq!(losses.len(), model.n_iterations() + 1);
    assert_eq!(model.training_losses().len(), losses.len());
    let before = losses[losses.len() - 4];
    assert!(
        losses[losses.len() - 3..]
            .iter()
            .all(|&loss| loss >= before - 1e-7)
    );
    let again = estimator
        .fit_with_missing(records.view(), targets.view())
        .unwrap();
    assert_eq!(model, again);
}

#[test]
fn early_stopping_keeps_every_class_in_training() {
    let records = array![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]];
    let targets = array!["a", "a", "a", "b", "b", "b", "c"];

    let model = HistGradientBoostingClassifier::new()
        .with_min_samples_leaf(1)
        .unwrap()
        .with_early_stopping(Some(
            EarlyStopping::new().with_validation_fraction(0.5).unwrap(),
        ))
        .fit_with_missing(records.view(), targets.view())
        .unwrap();

    assert_eq!(model.classes(), ["a", "b", "c"]);
}

#[test]
fn integer_weights_match_repeated_rows() {
    let (records, signal) = reference_data();
    let weights = Array1::from_shape_fn(120, |row| f64::from(u8::try_from(row % 3).unwrap()));
    let repeated: Vec<usize> = (0..120).flat_map(|row| vec![row; row % 3]).collect();
    // Leaf limits count rows, so they must not bind.
    let estimator = HistGradientBoostingRegressor::new()
        .with_max_iterations(5)
        .unwrap()
        .with_max_depth(Some(2))
        .with_min_samples_leaf(1)
        .unwrap();

    let weighted = estimator
        .fit_with_missing_weighted(records.view(), signal.view(), weights.view())
        .unwrap();
    let duplicated = estimator
        .fit_with_missing(
            records.select(ndarray::Axis(0), &repeated).view(),
            signal.select(ndarray::Axis(0), &repeated).view(),
        )
        .unwrap();

    assert_close(
        &weighted.predict(queries().view()).unwrap(),
        &duplicated.predict(queries().view()).unwrap(),
    );
}

#[test]
fn balanced_class_weights_favor_the_rare_class() {
    let records = Array2::from_shape_fn((40, 1), |(row, _)| {
        f64::from(u8::try_from(row % 2).unwrap())
    });
    let targets = Array1::from_shape_fn(40, |row| u8::from(row % 8 == 1));
    let dataset = Dataset::new(records, targets).unwrap();

    let uniform = HistGradientBoostingClassifier::new().fit(&dataset).unwrap();
    let balanced = HistGradientBoostingClassifier::new()
        .with_class_weight(ClassWeight::Balanced)
        .fit_weighted(&dataset, Array1::ones(40).view())
        .unwrap();

    assert_eq!(uniform.predict(array![[1.0]].view()).unwrap(), array![0]);
    assert_eq!(balanced.predict(array![[1.0]].view()).unwrap(), array![1]);
}

#[test]
fn implements_the_model_traits() {
    let dataset = Dataset::new(array![[1.0], [2.0]], array![1.0, 2.0]).unwrap();

    let model = FitWeighted::fit_weighted(
        &HistGradientBoostingRegressor::new(),
        &dataset,
        (),
        array![1.0, 3.0].view(),
    )
    .unwrap();

    let predictions = Predict::predict(&model, dataset.records()).unwrap();
    assert!((predictions[0] - 1.75).abs() < 1e-12);
}

#[test]
fn rejects_invalid_options() {
    let regressor = HistGradientBoostingRegressor::new;
    assert_eq!(
        regressor().with_max_iterations(0),
        Err(MlError::InvalidMaxIterations(0))
    );
    assert_eq!(
        regressor().with_learning_rate(0.0),
        Err(MlError::InvalidLearningRate(0.0))
    );
    assert_eq!(
        regressor().with_max_leaf_nodes(1),
        Err(MlError::InvalidMaxLeafNodes(1))
    );
    assert_eq!(
        regressor().with_min_samples_leaf(0),
        Err(MlError::InvalidMinSamplesLeaf(0))
    );
    assert_eq!(
        regressor().with_l2_regularization(-1.0),
        Err(MlError::InvalidRegularization(-1.0))
    );
    assert_eq!(
        regressor().with_max_bins(256),
        Err(MlError::InvalidMaxBins(256))
    );
    assert_eq!(
        EarlyStopping::new().with_validation_fraction(1.0),
        Err(MlError::InvalidValidationFraction(1.0))
    );
    assert_eq!(
        EarlyStopping::new().with_patience(0),
        Err(MlError::InvalidPatience(0))
    );
    assert_eq!(
        EarlyStopping::new().with_tolerance(0.0),
        Err(MlError::InvalidTolerance(0.0))
    );
}

#[test]
fn rejects_invalid_data() {
    let regressor = HistGradientBoostingRegressor::new();
    let records = array![[1.0], [2.0]];

    assert_eq!(
        regressor.fit_with_missing(
            array![[f64::INFINITY], [1.0]].view(),
            array![1.0, 2.0].view()
        ),
        Err(MlError::InfiniteFeature { row: 0, column: 0 })
    );
    assert_eq!(
        regressor.fit_with_missing(records.view(), array![1.0].view()),
        Err(MlError::MismatchedSampleCount {
            feature_rows: 2,
            target_count: 1
        })
    );
    assert_eq!(
        regressor.fit_with_missing(records.view(), array![1.0, NAN].view()),
        Err(MlError::NonFiniteActualTarget { index: 1 })
    );
    assert_eq!(
        HistGradientBoostingClassifier::new().fit_with_missing(records.view(), array![1, 1].view()),
        Err(MlError::InsufficientClasses {
            required: 2,
            actual: 1
        })
    );
    let model = regressor
        .fit_with_missing(records.view(), array![1.0, 2.0].view())
        .unwrap();
    assert_eq!(
        model.predict(array![[1.0, 2.0]].view()),
        Err(MlError::MismatchedFeatureCount {
            expected: 1,
            actual: 2
        })
    );
}

#[cfg(feature = "serde")]
#[test]
fn survives_a_json_round_trip() {
    // The only split separates missing values from observed ones.
    let records = array![[1.0], [1.0], [NAN], [NAN]];
    let targets = array![0, 0, 1, 1];
    let model = HistGradientBoostingClassifier::new()
        .with_min_samples_leaf(1)
        .unwrap()
        .fit_with_missing(records.view(), targets.view())
        .unwrap();

    let json = serde_json::to_string(&model).unwrap();
    let restored: machlearn::FittedHistGradientBoostingClassifier<i32> =
        serde_json::from_str(&json).unwrap();

    // JSON may round the last digit of a leaf value.
    assert_eq!(restored.predict(records.view()).unwrap(), targets);
    assert_close(
        &restored.predict_probabilities(records.view()).unwrap(),
        &model.predict_probabilities(records.view()).unwrap(),
    );
}
