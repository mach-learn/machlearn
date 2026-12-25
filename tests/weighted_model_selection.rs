//! Integration tests for sample weights in cross-validation and
//! hyperparameter search.

use machlearn::{
    AdaBoostClassifier, BernoulliNaiveBayes, Dataset, DecisionTreeClassifier,
    DecisionTreeRegressor, ElasticNetRegression, Fit, FitWeighted, Fold, GaussianNaiveBayes,
    GradientBoostingClassifier, GradientBoostingRegressor, KFold, LassoRegression,
    LinearRegression, LogisticRegression, MlError, MulticlassGradientBoostingClassifier,
    MulticlassLogisticRegression, MultinomialNaiveBayes, ParameterGrid, ParameterSet, Pipeline,
    Predict, RandomForestClassifier, RandomForestRegressor, Result, RidgeRegression,
    ScoreDirection, StandardScaler, cross_validate, cross_validate_with_weights, grid_search,
    grid_search_with_weights, mean_squared_error, mean_squared_error_with_weights,
    randomized_search, randomized_search_with_weights,
};
use ndarray::{Array1, ArrayView1, ArrayView2, Axis, array};

fn dataset() -> Dataset<f64> {
    Dataset::new(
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
        array![1.3, 2.9, 0.4, 3.1, 3.8, 2.2, 2.7, 3.3, 1.9, 8.7, 8.1, 9.6],
    )
    .unwrap()
}

fn weights() -> Array1<f64> {
    array![
        0.5, 2.25, 1.1, 0.75, 3.0, 1.6, 0.35, 2.7, 1.45, 0.9, 1.85, 0.6
    ]
}

fn folds() -> Vec<Fold> {
    KFold::new(3).unwrap().split(12).unwrap()
}

fn alpha_grid() -> ParameterGrid {
    ParameterGrid::default()
        .with_parameter("alpha", [0.0, 0.1, 1.0, 10.0])
        .unwrap()
}

fn alpha(parameters: &ParameterSet) -> f64 {
    parameters.get("alpha").unwrap().as_f64().unwrap()
}

fn ridge(parameters: &ParameterSet) -> Result<RidgeRegression> {
    RidgeRegression::new(alpha(parameters))
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (left, right) in actual.iter().zip(expected) {
        assert!((left - right).abs() < 1.0e-9, "{actual:?} != {expected:?}");
    }
}

// References come from scikit-learn 1.10.0 with metadata routing, sending the
// same sample weights to `Ridge.fit` and, where noted, to the scorer.

#[test]
fn weighted_cross_validation_matches_sklearn() {
    let ridge = RidgeRegression::new(1.0).unwrap();

    let weighted = cross_validate_with_weights(
        &ridge,
        &dataset(),
        weights().view(),
        &folds(),
        mean_squared_error_with_weights,
    )
    .unwrap();
    assert_close(
        weighted.scores(),
        &[
            0.175_435_451_827_506,
            0.116_954_034_198_997,
            0.615_804_674_827_924,
        ],
    );

    let weighted_fit_only = cross_validate_with_weights(
        &ridge,
        &dataset(),
        weights().view(),
        &folds(),
        |actual, predicted, _weights| mean_squared_error(actual, predicted),
    )
    .unwrap();
    assert_close(
        weighted_fit_only.scores(),
        &[
            0.243_721_347_515_330,
            0.091_363_966_876_482,
            0.731_025_326_205_822,
        ],
    );
}

#[test]
fn pipelines_pass_weights_to_their_estimator() {
    let pipeline = || {
        Pipeline::new()
            .then(StandardScaler::default())
            .with_estimator(RidgeRegression::new(1.0).unwrap())
    };

    let scores = cross_validate_with_weights(
        &pipeline(),
        &dataset(),
        weights().view(),
        &folds(),
        mean_squared_error_with_weights,
    )
    .unwrap();
    assert_close(
        scores.scores(),
        &[
            0.329_787_208_012_654,
            0.092_992_152_111_456,
            0.149_463_610_220_995,
        ],
    );

    // A row without weight must not influence the scaler either.
    let dataset = dataset();
    let mut weights = weights();
    weights[11] = 0.0;
    let kept: Vec<usize> = (0..11).collect();
    let remaining = Dataset::new(
        dataset.records().select(Axis(0), &kept),
        dataset.targets().select(Axis(0), &kept),
    )
    .unwrap();
    let ignored: Array1<f64> = pipeline()
        .fit_weighted(&dataset, weights.view())
        .unwrap()
        .predict(dataset.records())
        .unwrap();
    let absent: Array1<f64> = pipeline()
        .fit_weighted(&remaining, weights.select(Axis(0), &kept).view())
        .unwrap()
        .predict(dataset.records())
        .unwrap();
    assert_eq!(ignored, absent);
}

#[test]
fn weights_can_change_the_grid_search_winner() {
    let search = |weights: Array1<f64>| {
        grid_search_with_weights(
            &alpha_grid(),
            ridge,
            &dataset(),
            weights.view(),
            &folds(),
            mean_squared_error_with_weights,
            ScoreDirection::Minimize,
        )
        .unwrap()
    };
    let means = |result: &machlearn::GridSearchResult| -> Vec<f64> {
        let mut entries: Vec<_> = result
            .entries()
            .iter()
            .map(|entry| (alpha(entry.parameters()), entry.mean_score()))
            .collect();
        entries.sort_by(|left, right| left.0.total_cmp(&right.0));
        entries.into_iter().map(|(_alpha, mean)| mean).collect()
    };

    let weighted = search(weights());
    assert_close(
        &means(&weighted),
        &[
            0.670_515_797_669_103,
            0.461_333_412_902_489,
            0.302_731_386_951_476,
            5.130_628_026_716_234,
        ],
    );
    assert_close(&[alpha(weighted.best().unwrap().parameters())], &[1.0]);

    let unit = search(Array1::ones(12));
    assert_close(
        &means(&unit),
        &[
            0.623_173_524_068_147,
            0.381_064_209_294_656,
            0.638_872_118_859_941,
            7.284_995_446_499_306,
        ],
    );
    assert_close(&[alpha(unit.best().unwrap().parameters())], &[0.1]);
}

#[test]
fn unit_weights_match_the_unweighted_functions() {
    let (dataset, folds, grid) = (dataset(), folds(), alpha_grid());
    let ones = Array1::ones(12);
    let forest = RandomForestRegressor::new().with_n_estimators(5).unwrap();

    assert_eq!(
        cross_validate_with_weights(
            &forest,
            &dataset,
            ones.view(),
            &folds,
            mean_squared_error_with_weights,
        ),
        cross_validate(&forest, &dataset, &folds, mean_squared_error)
    );
    assert_eq!(
        grid_search_with_weights(
            &grid,
            ridge,
            &dataset,
            ones.view(),
            &folds,
            mean_squared_error_with_weights,
            ScoreDirection::Minimize,
        ),
        grid_search(
            &grid,
            ridge,
            &dataset,
            &folds,
            mean_squared_error,
            ScoreDirection::Minimize,
        )
    );
    assert_eq!(
        randomized_search_with_weights(
            &grid,
            6,
            3,
            ridge,
            &dataset,
            ones.view(),
            &folds,
            mean_squared_error_with_weights,
            ScoreDirection::Minimize,
        ),
        randomized_search(
            &grid,
            6,
            3,
            ridge,
            &dataset,
            &folds,
            mean_squared_error,
            ScoreDirection::Minimize,
        )
    );
}

#[test]
fn randomized_search_scores_each_draw_with_weights() {
    let result = randomized_search_with_weights(
        &alpha_grid(),
        5,
        11,
        ridge,
        &dataset(),
        weights().view(),
        &folds(),
        mean_squared_error_with_weights,
        ScoreDirection::Minimize,
    )
    .unwrap();

    assert_eq!(result.len(), 5);
    for entry in result.entries() {
        let expected = cross_validate_with_weights(
            &ridge(entry.parameters()).unwrap(),
            &dataset(),
            weights().view(),
            &folds(),
            mean_squared_error_with_weights,
        )
        .unwrap();
        assert_eq!(entry.scores(), &expected);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_functions_match_the_serial_ones() {
    use machlearn::{
        cross_validate_parallel_with_weights, grid_search_parallel_with_weights,
        randomized_search_parallel_with_weights,
    };

    let (dataset, folds, grid, weights) = (dataset(), folds(), alpha_grid(), weights());
    let weights = weights.view();
    let ridge_model = RidgeRegression::new(1.0).unwrap();
    let scorer = mean_squared_error_with_weights;
    let direction = ScoreDirection::Minimize;

    assert_eq!(
        cross_validate_parallel_with_weights(&ridge_model, &dataset, weights, &folds, scorer),
        cross_validate_with_weights(&ridge_model, &dataset, weights, &folds, scorer)
    );
    assert_eq!(
        grid_search_parallel_with_weights(
            &grid, ridge, &dataset, weights, &folds, scorer, direction
        ),
        grid_search_with_weights(&grid, ridge, &dataset, weights, &folds, scorer, direction)
    );
    assert_eq!(
        randomized_search_parallel_with_weights(
            &grid, 6, 3, ridge, &dataset, weights, &folds, scorer, direction
        ),
        randomized_search_with_weights(
            &grid, 6, 3, ridge, &dataset, weights, &folds, scorer, direction
        )
    );

    let negative = Array1::from_elem(12, -1.0);
    assert_eq!(
        cross_validate_parallel_with_weights(
            &ridge_model,
            &dataset,
            negative.view(),
            &folds,
            scorer
        ),
        Err(MlError::InvalidSampleWeight {
            index: 0,
            value: -1.0,
        })
    );
}

#[test]
fn rejects_unusable_weights() {
    let validate = |weights: Array1<f64>| {
        cross_validate_with_weights(
            &RidgeRegression::new(1.0).unwrap(),
            &dataset(),
            weights.view(),
            &folds(),
            mean_squared_error_with_weights,
        )
        .unwrap_err()
    };

    assert_eq!(
        validate(Array1::ones(11)),
        MlError::MismatchedSampleWeightCount {
            expected: 12,
            actual: 11,
        }
    );
    // The index refers to the whole dataset, not to one fold.
    let mut negative = weights();
    negative[9] = -2.0;
    assert_eq!(
        validate(negative),
        MlError::InvalidSampleWeight {
            index: 9,
            value: -2.0,
        }
    );
    // Folds are consecutive, so the first one has no weight to score with.
    let unscorable = Array1::from_shape_fn(12, |row| if row < 4 { 0.0 } else { 1.0 });
    assert_eq!(validate(unscorable), MlError::InvalidTotalSampleWeight(0.0));
}

struct MeanRegressor;

struct FittedMeanRegressor {
    mean: f64,
}

impl Fit<&Dataset<f64>, ()> for MeanRegressor {
    type Fitted = FittedMeanRegressor;

    fn fit(&self, dataset: &Dataset<f64>, (): ()) -> Result<Self::Fitted> {
        self.fit_weighted(dataset, (), Array1::ones(dataset.n_samples()).view())
    }
}

impl FitWeighted<&Dataset<f64>, ()> for MeanRegressor {
    fn fit_weighted(
        &self,
        dataset: &Dataset<f64>,
        (): (),
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self::Fitted> {
        Ok(FittedMeanRegressor {
            mean: dataset.targets().dot(&weights) / weights.sum(),
        })
    }
}

impl<'a> Predict<ArrayView2<'a, f64>> for FittedMeanRegressor {
    type Output = Array1<f64>;

    fn predict(&self, features: ArrayView2<'a, f64>) -> Result<Self::Output> {
        Ok(Array1::from_elem(features.nrows(), self.mean))
    }
}

#[test]
fn custom_estimators_receive_the_weights_of_their_rows() {
    let dataset = Dataset::new(
        array![[0.0], [0.0], [0.0], [0.0]],
        array![0.0, 10.0, 20.0, 60.0],
    )
    .unwrap();
    let folds = KFold::new(2).unwrap().split(4).unwrap();

    let scores = cross_validate_with_weights(
        &MeanRegressor,
        &dataset,
        array![1.0, 3.0, 3.0, 1.0].view(),
        &folds,
        |actual, predicted, weights| Ok(predicted[0] + actual.dot(&weights) / 1000.0),
    )
    .unwrap();

    // Weighted means are 7.5 for the first two rows and 30 for the last two;
    // the test rows' weighted totals are 30 and 120.
    assert_close(scores.scores(), &[30.03, 7.62]);
}

#[test]
fn every_weighted_estimator_implements_the_trait() {
    /// Compares the trait method with the unweighted fit it extends.
    fn check<Target, Estimator, Model>(estimator: &Estimator, dataset: &Dataset<Target>)
    where
        for<'d> Estimator: FitWeighted<&'d Dataset<Target>, (), Fitted = Model>,
        for<'f> Model: Predict<ArrayView2<'f, f64>, Output = Array1<Target>>,
        Target: PartialEq + std::fmt::Debug,
    {
        let ones = Array1::ones(dataset.n_samples());
        let weighted = estimator.fit_weighted(dataset, (), ones.view()).unwrap();
        let plain = estimator.fit(dataset, ()).unwrap();
        assert_eq!(
            weighted.predict(dataset.records()).unwrap(),
            plain.predict(dataset.records()).unwrap()
        );
    }

    let regression = dataset();
    check(&LinearRegression::new(), &regression);
    check(&RidgeRegression::new(1.0).unwrap(), &regression);
    check(&LassoRegression::new(0.1).unwrap(), &regression);
    check(&ElasticNetRegression::new(0.1, 0.5).unwrap(), &regression);
    check(&DecisionTreeRegressor::new(), &regression);
    check(&RandomForestRegressor::new(), &regression);
    check(&GradientBoostingRegressor::new(), &regression);

    let labelled =
        |labels: Array1<usize>| Dataset::new(regression.records().to_owned(), labels).unwrap();
    let binary = labelled(array![0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1]);
    check(&LogisticRegression::new(), &binary);
    check(&DecisionTreeClassifier::new(), &binary);
    check(&RandomForestClassifier::new(), &binary);
    check(&GradientBoostingClassifier::new(), &binary);
    check(&AdaBoostClassifier::new(), &binary);

    let multiclass = labelled(array![0, 0, 1, 0, 1, 1, 2, 1, 2, 2, 1, 1]);
    check(&MulticlassLogisticRegression::new(), &multiclass);
    check(&MulticlassGradientBoostingClassifier::new(), &multiclass);
    check(&GaussianNaiveBayes::new(), &multiclass);
    check(&MultinomialNaiveBayes::new(), &multiclass);
    check(&BernoulliNaiveBayes::new(), &multiclass);
}
