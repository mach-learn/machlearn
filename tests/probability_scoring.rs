//! Integration tests for scoring classifiers by their probabilities in model
//! selection.

use machlearn::{
    AdaBoostClassifier, BernoulliNaiveBayes, Dataset, DecisionTreeClassifier, Fit, FitWeighted,
    FittedProbabilityEstimator, Fold, GaussianNaiveBayes, GradientBoostingClassifier,
    GridSearchEntry, KFold, LinearDiscriminantAnalysis, LogisticRegression, MlError,
    MulticlassGradientBoostingClassifier, MulticlassLogisticRegression, MultinomialNaiveBayes,
    ParameterGrid, ParameterSet, Pipeline, PredictProbabilities, ProbabilityEstimator,
    RandomForestClassifier, Result, ScoreDirection, StandardScaler, StratifiedKFold,
    binary_log_loss, cross_validate, cross_validate_with_weights, grid_search,
    grid_search_with_weights, learning_curve, multiclass_log_loss,
    multiclass_log_loss_with_weights, permutation_importance, probability_scorer,
    probability_scorer_with_weights, randomized_search, randomized_search_with_weights,
    roc_auc_score, roc_auc_score_ovr, roc_auc_score_ovr_with_weights, validation_curve,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

/// Overlapping classes, so that no model is certain. Only the first feature
/// says anything about the class.
#[allow(clippy::cast_precision_loss)]
fn dataset(labels: &[&'static str]) -> Dataset<&'static str> {
    let n_samples = 48;
    let class = |row: usize| row % labels.len();
    let records = Array2::from_shape_fn((n_samples, 2), |(row, column)| {
        let noise = ((row * 37 + column * 11) % 23) as f64 / 8.0;
        if column == 0 {
            class(row) as f64 * 1.5 + noise
        } else {
            noise
        }
    });
    let targets = Array1::from_shape_fn(n_samples, |row| labels[class(row)]);
    Dataset::new(records, targets).unwrap()
}

fn binary() -> Dataset<&'static str> {
    dataset(&["no", "yes"])
}

fn three_classes() -> Dataset<&'static str> {
    dataset(&["a", "b", "c"])
}

fn folds<Label: Ord + Clone>(dataset: &Dataset<Label>) -> Vec<Fold> {
    let splitter = StratifiedKFold::new(3).unwrap().with_shuffle(true);
    splitter.split(&dataset.targets().to_vec()).unwrap()
}

fn select<Label: Clone>(dataset: &Dataset<Label>, rows: &[usize]) -> Dataset<Label> {
    Dataset::new(
        dataset.records().select(Axis(0), rows),
        dataset.targets().select(Axis(0), rows),
    )
    .unwrap()
}

#[allow(clippy::cast_precision_loss)]
fn weights() -> Array1<f64> {
    Array1::from_shape_fn(48, |row| 0.5 + (row % 5) as f64)
}

fn depth_grid() -> ParameterGrid {
    ParameterGrid::default()
        .with_parameter("max_depth", [1_u64, 2, 6])
        .unwrap()
}

#[allow(clippy::unnecessary_wraps)]
fn tree(parameters: &ParameterSet) -> Result<ProbabilityEstimator<DecisionTreeClassifier>> {
    let depth = parameters.get("max_depth").unwrap().as_u64().unwrap();
    let depth = usize::try_from(depth).unwrap();
    Ok(ProbabilityEstimator::new(
        DecisionTreeClassifier::new().with_max_depth(Some(depth)),
    ))
}

#[test]
fn scores_match_a_manual_loop() {
    let dataset = three_classes();
    let folds = folds(&dataset);
    let estimator = GaussianNaiveBayes::new();
    let wrapped = ProbabilityEstimator::new(estimator);
    let losses = cross_validate(
        &wrapped,
        &dataset,
        &folds,
        probability_scorer(multiclass_log_loss),
    )
    .unwrap();
    let areas = cross_validate(
        &wrapped,
        &dataset,
        &folds,
        probability_scorer(roc_auc_score_ovr),
    )
    .unwrap();

    for (index, fold) in folds.iter().enumerate() {
        let testing = select(&dataset, fold.test_indices());
        let model = estimator
            .fit(&select(&dataset, fold.train_indices()))
            .unwrap();
        let probabilities = model.predict_probabilities(testing.records()).unwrap();
        let score = |metric: fn(_, _, &[_]) -> Result<f64>| {
            metric(testing.targets(), probabilities.view(), model.classes()).unwrap()
        };
        assert!((losses.scores()[index] - score(multiclass_log_loss)).abs() < 1e-12);
        assert!((areas.scores()[index] - score(roc_auc_score_ovr)).abs() < 1e-12);
    }
}

#[test]
fn weighted_scores_match_a_manual_loop() {
    let dataset = three_classes();
    let folds = folds(&dataset);
    let weights = weights();
    let estimator = GaussianNaiveBayes::new();
    let scores = cross_validate_with_weights(
        &ProbabilityEstimator::new(estimator),
        &dataset,
        weights.view(),
        &folds,
        probability_scorer_with_weights(multiclass_log_loss_with_weights),
    )
    .unwrap();

    for (fold, &score) in folds.iter().zip(scores.scores()) {
        let testing = select(&dataset, fold.test_indices());
        let training_weights = weights.select(Axis(0), fold.train_indices());
        let model = estimator
            .fit_weighted(
                &select(&dataset, fold.train_indices()),
                training_weights.view(),
            )
            .unwrap();
        let expected = multiclass_log_loss_with_weights(
            testing.targets(),
            model
                .predict_probabilities(testing.records())
                .unwrap()
                .view(),
            model.classes(),
            weights.select(Axis(0), fold.test_indices()).view(),
        )
        .unwrap();
        assert!((score - expected).abs() < 1e-12);
    }
}

#[test]
fn binary_metrics_can_use_the_positive_column() {
    let dataset = binary();
    let folds = folds(&dataset);
    let estimator = ProbabilityEstimator::new(LogisticRegression::new());
    let area = cross_validate(
        &estimator,
        &dataset,
        &folds,
        probability_scorer(
            |actual: ArrayView1<'_, &str>, probabilities: ArrayView2<'_, f64>, classes: &[&str]| {
                roc_auc_score(actual, probabilities.column(1), &classes[1])
            },
        ),
    )
    .unwrap();
    let loss = cross_validate(
        &estimator,
        &dataset,
        &folds,
        probability_scorer(|actual, probabilities, classes| {
            binary_log_loss(actual, probabilities.column(1), &classes[1])
        }),
    )
    .unwrap();
    let area_ovr = cross_validate(
        &estimator,
        &dataset,
        &folds,
        probability_scorer(roc_auc_score_ovr),
    )
    .unwrap();
    let loss_multiclass = cross_validate(
        &estimator,
        &dataset,
        &folds,
        probability_scorer(multiclass_log_loss),
    )
    .unwrap();
    for fold in 0..3 {
        assert!((area.scores()[fold] - area_ovr.scores()[fold]).abs() < 1e-12);
        assert!((loss.scores()[fold] - loss_multiclass.scores()[fold]).abs() < 1e-12);
    }
}

fn assert_scores<Estimator, Model>(estimator: Estimator, dataset: &Dataset<&'static str>)
where
    for<'d> Estimator: Fit<&'d Dataset<&'static str>, (), Fitted = Model>
        + FitWeighted<&'d Dataset<&'static str>, (), Fitted = Model>,
    Model: PredictProbabilities<Label = &'static str>,
{
    let folds = folds(dataset);
    let estimator = ProbabilityEstimator::new(estimator);
    let plain = cross_validate(
        &estimator,
        dataset,
        &folds,
        probability_scorer(roc_auc_score_ovr),
    )
    .unwrap();
    let weighted = cross_validate_with_weights(
        &estimator,
        dataset,
        Array1::ones(48).view(),
        &folds,
        probability_scorer_with_weights(roc_auc_score_ovr_with_weights),
    )
    .unwrap();
    assert!(plain.mean() > 0.6);
    assert!((plain.mean() - weighted.mean()).abs() < 1e-6);
}

#[test]
fn every_classifier_with_probabilities_is_supported() {
    let two = binary();
    assert_scores(LogisticRegression::new(), &two);
    assert_scores(GradientBoostingClassifier::new(), &two);
    assert_scores(AdaBoostClassifier::new(), &two);

    let three = three_classes();
    assert_scores(MulticlassLogisticRegression::new(), &three);
    assert_scores(MulticlassGradientBoostingClassifier::new(), &three);
    assert_scores(
        DecisionTreeClassifier::new().with_max_depth(Some(2)),
        &three,
    );
    assert_scores(RandomForestClassifier::new(), &three);
    assert_scores(GaussianNaiveBayes::new(), &three);
    assert_scores(MultinomialNaiveBayes::new(), &three);
    assert_scores(BernoulliNaiveBayes::new().with_binarize(Some(2.5)), &three);

    // Discriminant analysis has no weighted fit.
    let scores = cross_validate(
        &ProbabilityEstimator::new(LinearDiscriminantAnalysis::new()),
        &three,
        &folds(&three),
        probability_scorer(roc_auc_score_ovr),
    )
    .unwrap();
    assert!(scores.mean() > 0.6);
}

#[test]
fn pipelines_are_supported() {
    let pipeline = Pipeline::new()
        .then(StandardScaler::default())
        .with_estimator(LogisticRegression::new());
    assert_scores(pipeline, &binary());
}

#[test]
fn searches_rank_by_probability_score() {
    let dataset = three_classes();
    let folds = folds(&dataset);
    let grid = depth_grid();
    let loss = || probability_scorer(multiclass_log_loss);
    let direction = ScoreDirection::Minimize;
    let result = grid_search(&grid, tree, &dataset, &folds, loss(), direction).unwrap();
    assert_eq!(result.len(), 3);
    for entry in result.entries() {
        let estimator = tree(entry.parameters()).unwrap();
        let expected = cross_validate(&estimator, &dataset, &folds, loss()).unwrap();
        assert_eq!(entry.scores(), &expected);
    }
    let means: Vec<_> = result
        .entries()
        .iter()
        .map(GridSearchEntry::mean_score)
        .collect();
    assert!(means.is_sorted());
    assert!(means[0] < means[2]);
    let sampled =
        randomized_search(&grid, 3, 1, tree, &dataset, &folds, loss(), direction).unwrap();
    assert_eq!(sampled.best(), result.best());

    let weights = weights();
    let loss = || probability_scorer_with_weights(multiclass_log_loss_with_weights);
    let weighted = grid_search_with_weights(
        &grid,
        tree,
        &dataset,
        weights.view(),
        &folds,
        loss(),
        direction,
    )
    .unwrap();
    assert_ne!(weighted, result);
    let sampled = randomized_search_with_weights(
        &grid,
        3,
        1,
        tree,
        &dataset,
        weights.view(),
        &folds,
        loss(),
        direction,
    )
    .unwrap();
    assert_eq!(sampled.best(), weighted.best());
}

#[test]
fn curves_are_supported() {
    let dataset = three_classes();
    let folds = folds(&dataset);
    let scorer = || probability_scorer(roc_auc_score_ovr);
    let estimator = ProbabilityEstimator::new(GaussianNaiveBayes::new());
    let expected = cross_validate(&estimator, &dataset, &folds, scorer()).unwrap();

    let curve = learning_curve(&estimator, &[20, 32], &dataset, &folds, scorer()).unwrap();
    assert_eq!(curve.test_scores().row(1).to_vec(), expected.scores());

    let factory = |&smoothing: &f64| {
        let estimator = GaussianNaiveBayes::new().with_var_smoothing(smoothing)?;
        Ok(ProbabilityEstimator::new(estimator))
    };
    let curve = validation_curve(&[1e-9, 1.0], factory, &dataset, &folds, scorer()).unwrap();
    assert_eq!(curve.test_scores().row(0).to_vec(), expected.scores());
}

#[test]
fn permutation_importance_accepts_a_borrowed_model() {
    let dataset = three_classes();
    let model = GaussianNaiveBayes::new().fit(&dataset).unwrap();
    let result = permutation_importance(
        &FittedProbabilityEstimator::new(&model),
        &dataset,
        probability_scorer(multiclass_log_loss),
        ScoreDirection::Minimize,
        5,
        3,
    )
    .unwrap();
    let importances = result.importances_mean();
    assert!(importances[0] > importances[1]);
    assert_eq!(model.classes(), ["a", "b", "c"]);
}

#[test]
fn a_class_missing_from_training_is_an_error() {
    let dataset = Dataset::new(
        Array2::from_shape_fn((6, 1), |(row, _)| f64::from(u8::try_from(row).unwrap())),
        Array1::from_vec(vec![0, 1, 0, 1, 2, 2]),
    )
    .unwrap();
    let result = cross_validate(
        &ProbabilityEstimator::new(DecisionTreeClassifier::new()),
        &dataset,
        &KFold::new(3).unwrap().split(6).unwrap(),
        probability_scorer(multiclass_log_loss),
    );
    assert_eq!(result, Err(MlError::UnknownLabel { index: 0 }));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_versions_give_the_same_scores() {
    use machlearn::{cross_validate_parallel, grid_search_parallel};

    let dataset = three_classes();
    let folds = folds(&dataset);
    let loss = || probability_scorer(multiclass_log_loss);
    let estimator = ProbabilityEstimator::new(GaussianNaiveBayes::new());
    assert_eq!(
        cross_validate_parallel(&estimator, &dataset, &folds, loss()),
        cross_validate(&estimator, &dataset, &folds, loss()),
    );
    let direction = ScoreDirection::Minimize;
    let grid = depth_grid();
    assert_eq!(
        grid_search_parallel(&grid, tree, &dataset, &folds, loss(), direction),
        grid_search(&grid, tree, &dataset, &folds, loss(), direction),
    );
}
