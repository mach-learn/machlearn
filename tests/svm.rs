//! Integration tests for support vector machines.

use machlearn::{
    ClassWeight, Dataset, Gamma, Kernel, MlError, SupportVectorClassifier, SupportVectorRegressor,
};
use ndarray::{Array1, Array2, array};

fn records() -> Array2<f64> {
    array![
        [0.0, 0.0],
        [1.0, 0.5],
        [0.5, 1.0],
        [3.0, 3.0],
        [4.0, 2.5],
        [2.5, 4.0],
        [1.8, 1.6],
        [2.0, 2.2]
    ]
}

fn queries() -> Array2<f64> {
    array![[0.5, 0.5], [2.0, 2.0], [3.5, 3.0]]
}

fn binary() -> Dataset<u8> {
    Dataset::new(records(), array![0, 0, 0, 1, 1, 1, 1, 0]).unwrap()
}

fn three_classes() -> Dataset<u8> {
    Dataset::new(records(), array![0, 0, 0, 1, 1, 2, 1, 2]).unwrap()
}

fn continuous() -> Dataset<f64> {
    Dataset::new(records(), array![0.0, 1.2, 1.4, 6.1, 6.4, 6.6, 3.3, 4.1]).unwrap()
}

/// A fixed width, because the default is computed from the rows that have
/// weight, while scikit-learn's also counts rows of weight zero.
fn quarter() -> Kernel {
    Kernel::Rbf {
        gamma: Gamma::Value(0.25),
    }
}

fn weights() -> Array1<f64> {
    array![1.0, 2.0, 0.0, 1.0, 0.5, 1.0, 3.0, 1.0]
}

fn assert_close(actual: impl IntoIterator<Item = f64>, expected: &[f64]) {
    let actual: Vec<f64> = actual.into_iter().collect();
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}

/// Reference values come from `sklearn.svm.SVC(tol=1e-10)`.
/// The polynomial ones instead solve the optimality conditions on its support
/// set in double precision, because its single-precision kernel is only good
/// to about `1e-5` here.
#[test]
fn binary_decisions_match_scikit_learn_for_every_kernel() {
    let cases: [(Kernel, [f64; 3], f64, &[usize]); 4] = [
        (
            Kernel::Linear,
            [
                -1.280_487_860_702_89,
                0.087_805_199_041_60,
                1.280_488_432_907_48,
            ],
            -1.736_585_547_284_38,
            &[1, 3, 6, 7],
        ),
        (
            Kernel::default(),
            [
                -1.126_083_615_755_44,
                0.104_817_121_572_81,
                1.091_361_512_721_07,
            ],
            0.141_988_284_964_44,
            &[0, 1, 2, 3, 4, 5, 6, 7],
        ),
        (
            Kernel::Polynomial {
                gamma: Gamma::Value(0.5),
                degree: 3,
                coef0: 1.0,
            },
            [
                -1.170_765_576_131_01,
                -0.945_145_270_559_03,
                2.557_664_503_628_73,
            ],
            -1.085_324_048_139_83,
            &[1, 3, 5, 6, 7],
        ),
        (
            Kernel::Sigmoid {
                gamma: Gamma::Value(0.1),
                coef0: 0.0,
            },
            [
                -0.240_175_007_927_51,
                0.908_961_398_098_85,
                0.954_603_214_506_57,
            ],
            -0.971_224_635_839_46,
            &[0, 1, 2, 3, 4, 5, 6, 7],
        ),
    ];
    for (kernel, decisions, intercept, support) in cases {
        let model = SupportVectorClassifier::new()
            .with_kernel(kernel)
            .with_tolerance(1e-10)
            .unwrap()
            .fit(&binary())
            .unwrap();

        assert_close(
            model.decision_function(queries().view()).unwrap(),
            &decisions,
        );
        assert_close(model.intercepts().clone(), &[intercept]);
        assert_eq!(model.support_indices(), support);
    }
}

/// The balanced reference passes scikit-learn class weights computed from
/// weight totals, which is what `ClassWeight::Balanced` does.
#[test]
fn sample_and_class_weights_match_scikit_learn() {
    let plain = SupportVectorClassifier::new()
        .with_kernel(quarter())
        .with_tolerance(1e-10)
        .unwrap()
        .fit_weighted(&binary(), weights().view())
        .unwrap();
    assert_close(
        plain.decision_function(queries().view()).unwrap(),
        &[
            -0.836_180_867_473_74,
            1.283_579_116_861_32,
            1.106_373_726_983_17,
        ],
    );

    let model = SupportVectorClassifier::new()
        .with_kernel(quarter())
        .with_class_weight(ClassWeight::Balanced)
        .with_tolerance(1e-10)
        .unwrap()
        .fit_weighted(&binary(), weights().view())
        .unwrap();

    assert_close(
        model.decision_function(queries().view()).unwrap(),
        &[
            -1.027_543_976_537_80,
            0.865_373_880_451_67,
            1.098_336_851_271_03,
        ],
    );
    // Indices count the rows of the data as supplied, including ignored ones.
    assert!(!model.support_indices().contains(&2));
}

/// scikit-learn's `ovo` columns have the opposite sign: there a positive
/// score favors the first class of the pair.
#[test]
fn three_classes_vote_one_against_one() {
    let model = SupportVectorClassifier::new()
        .with_tolerance(1e-10)
        .unwrap()
        .fit(&three_classes())
        .unwrap();

    assert_close(
        model.decision_function(queries().view()).unwrap(),
        &[
            -1.167_245_777_746_08,
            -1.155_519_237_969_23,
            -0.889_821_091_364_26,
            0.705_170_159_074_02,
            0.754_368_373_723_36,
            -0.896_362_459_545_03,
            1.004_470_477_045_17,
            0.783_328_369_774_30,
            -0.887_674_575_356_71,
        ],
    );
    assert_eq!(model.predict(queries().view()).unwrap(), array![0, 1, 1]);
    assert_eq!(model.iterations().len(), 3);
}

/// Reference values come from `sklearn.svm.SVR(tol=1e-10)`.
#[test]
fn regression_matches_scikit_learn() {
    let regressor = SupportVectorRegressor::new().with_tolerance(1e-10).unwrap();

    let linear = regressor
        .with_kernel(Kernel::Linear)
        .fit(&continuous())
        .unwrap();
    assert_close(
        linear.predict(queries().view()).unwrap(),
        &[
            0.916_666_666_682_43,
            3.966_666_666_635_13,
            6.444_444_444_339_33,
        ],
    );
    assert_eq!(linear.support_indices(), [0, 1, 3, 5]);

    let rbf = regressor.fit(&continuous()).unwrap();
    assert_close(
        rbf.predict(queries().view()).unwrap(),
        &[
            1.291_655_240_659_13,
            3.953_884_950_496_48,
            5.949_209_154_977_25,
        ],
    );

    let weighted = regressor
        .with_kernel(quarter())
        .fit_weighted(&continuous(), weights().view())
        .unwrap();
    assert_close(
        weighted.predict(queries().view()).unwrap(),
        &[
            1.142_855_780_068_81,
            3.950_445_517_017_23,
            5.406_227_543_974_93,
        ],
    );
}

#[test]
fn a_target_inside_the_band_needs_no_support_vectors() {
    let data = Dataset::new(array![[0.0], [1.0]], array![5.0, 5.0]).unwrap();
    let model = SupportVectorRegressor::new().fit(&data).unwrap();

    assert!(model.support_indices().is_empty());
    assert_close(model.predict(array![[9.0]].view()).unwrap(), &[5.0]);
}

#[test]
fn rejects_invalid_settings_and_data() {
    assert_eq!(
        SupportVectorClassifier::new().with_c(0.0).unwrap_err(),
        MlError::InvalidPenalty(0.0)
    );
    assert_eq!(
        SupportVectorRegressor::new()
            .with_epsilon(-1.0)
            .unwrap_err(),
        MlError::InvalidEpsilon(-1.0)
    );
    let negative_gamma = SupportVectorClassifier::new().with_kernel(Kernel::Rbf {
        gamma: Gamma::Value(-1.0),
    });
    assert_eq!(
        negative_gamma.fit(&binary()).unwrap_err(),
        MlError::InvalidGamma(-1.0)
    );
    let one_class = Dataset::new(records(), Array1::<u8>::zeros(8)).unwrap();
    assert_eq!(
        SupportVectorClassifier::new().fit(&one_class).unwrap_err(),
        MlError::InsufficientClasses {
            required: 2,
            actual: 1
        }
    );
    assert_eq!(
        SupportVectorClassifier::new()
            .with_max_iterations(1)
            .unwrap()
            .fit(&binary())
            .unwrap_err(),
        MlError::OptimizationDidNotConverge { iterations: 1 }
    );
    let huge = Dataset::new(array![[1e200], [-1e200]], array![0, 1]).unwrap();
    assert!(matches!(
        SupportVectorClassifier::new()
            .with_kernel(Kernel::Linear)
            .fit(&huge)
            .unwrap_err(),
        MlError::NonFiniteKernel { .. }
    ));
}

#[test]
fn prediction_checks_the_feature_count() {
    let model = SupportVectorClassifier::new().fit(&binary()).unwrap();

    assert_eq!(
        model.predict(array![[1.0]].view()).unwrap_err(),
        MlError::MismatchedFeatureCount {
            expected: 2,
            actual: 1
        }
    );
}
