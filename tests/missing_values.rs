//! Model selection on records with missing values.

use machlearn::preprocessing::{Pipeline, SimpleImputer};
use machlearn::{
    Dataset, DatasetWithMissing, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    KFold, LinearRegression, MlError, ParameterGrid, Result, Samples, ScoreDirection, SplitOptions,
    StratifiedKFold, cross_validate, cross_validate_with_weights, grid_search, learning_curve,
    mean_squared_error, mean_squared_error_with_weights, permutation_importance, randomized_search,
    train_test_split, validation_curve,
};
use ndarray::{Array1, Array2, ArrayView1, Axis, array};

const ROWS: usize = 60;

/// Every seventh value of the first column is missing.
fn regression() -> Result<DatasetWithMissing> {
    let records = Array2::from_shape_fn((ROWS, 2), |(row, column)| {
        if column == 0 && row % 7 == 0 {
            f64::NAN
        } else {
            f64::from(u32::try_from((row * (column + 3)) % 17).unwrap_or(0))
        }
    });
    let targets = Array1::from_shape_fn(ROWS, |row| {
        f64::from(u32::try_from((row * 3) % 17).unwrap_or(0))
    });
    DatasetWithMissing::new(records, targets)
}

fn boosting() -> Result<HistGradientBoostingRegressor> {
    HistGradientBoostingRegressor::new()
        .with_max_iterations(10)?
        .with_min_samples_leaf(2)
}

#[test]
fn accepts_nan_but_not_infinity_or_mismatched_targets() {
    let dataset = DatasetWithMissing::new(array![[f64::NAN], [1.0]], array![1, 2]);
    assert!(dataset.is_ok());
    assert_eq!(
        DatasetWithMissing::new(array![[f64::INFINITY]], array![1]).unwrap_err(),
        MlError::InfiniteFeature { row: 0, column: 0 }
    );
    assert!(DatasetWithMissing::new(array![[1.0]], array![1, 2]).is_err());
}

#[test]
fn selecting_and_splitting_keep_missing_values() -> Result<()> {
    let dataset = regression()?;
    let selected = dataset.select_rows(&[7, 1])?;
    assert!(selected.records()[[0, 0]].is_nan());
    assert_eq!(
        selected.targets()[1].to_bits(),
        dataset.targets()[1].to_bits()
    );

    let (train, test) = train_test_split(&dataset, SplitOptions::new(0.25))?;
    let missing =
        |data: &DatasetWithMissing| data.records().iter().filter(|value| value.is_nan()).count();
    assert_eq!(missing(&train) + missing(&test), missing(&dataset));
    Ok(())
}

#[test]
fn cross_validation_matches_fitting_every_fold_by_hand() -> Result<()> {
    let dataset = regression()?;
    let folds = KFold::new(4)?.split(ROWS)?;
    let weights = Array1::from_shape_fn(ROWS, |row| if row % 3 == 0 { 2.0 } else { 1.0 });

    let scores = cross_validate(&boosting()?, &dataset, &folds, mean_squared_error)?;
    let weighted = cross_validate_with_weights(
        &boosting()?,
        &dataset,
        weights.view(),
        &folds,
        mean_squared_error_with_weights,
    )?;

    for (index, fold) in folds.iter().enumerate() {
        let train = dataset.select_rows(fold.train_indices())?;
        let test = dataset.select_rows(fold.test_indices())?;
        let model = boosting()?.fit(&train)?;
        let predictions = model.predict(test.records())?;
        let expected = mean_squared_error(test.targets(), predictions.view())?;
        assert!((scores.scores()[index] - expected).abs() < 1e-12);

        let train_weights = weights.select(Axis(0), fold.train_indices());
        let test_weights = weights.select(Axis(0), fold.test_indices());
        let model = boosting()?.fit_weighted(&train, train_weights.view())?;
        let predictions = model.predict(test.records())?;
        let expected = mean_squared_error_with_weights(
            test.targets(),
            predictions.view(),
            test_weights.view(),
        )?;
        assert!((weighted.scores()[index] - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn searches_curves_and_importance_accept_missing_values() -> Result<()> {
    let dataset = regression()?;
    let folds = KFold::new(3)?.split(ROWS)?;
    let mut grid = ParameterGrid::new();
    grid.insert_parameter("leaf", [2_u64, 5])?;
    let factory = |parameters: &machlearn::ParameterSet| {
        let leaf = parameters
            .get("leaf")
            .and_then(machlearn::ParameterValue::as_u64);
        boosting()?.with_min_samples_leaf(usize::try_from(leaf.unwrap_or(2)).unwrap_or(2))
    };

    let found = grid_search(
        &grid,
        factory,
        &dataset,
        &folds,
        mean_squared_error,
        ScoreDirection::Minimize,
    )?;
    assert_eq!(found.entries().len(), 2);
    let sampled = randomized_search(
        &grid,
        1,
        0,
        factory,
        &dataset,
        &folds,
        mean_squared_error,
        ScoreDirection::Minimize,
    )?;
    assert_eq!(sampled.entries().len(), 1);

    let curve = learning_curve(
        &boosting()?,
        &[20, 40],
        &dataset,
        &folds,
        mean_squared_error,
    )?;
    assert_eq!(curve.test_scores().dim(), (2, 3));
    let curve = validation_curve(
        &[2, 5],
        |&leaf| boosting()?.with_min_samples_leaf(leaf),
        &dataset,
        &folds,
        mean_squared_error,
    )?;
    assert_eq!(curve.test_scores().dim(), (2, 3));

    let model = boosting()?.fit(&dataset)?;
    let importance = permutation_importance(
        &model,
        &dataset,
        mean_squared_error,
        ScoreDirection::Minimize,
        3,
        0,
    )?;
    assert_eq!(importance.importances().dim(), (2, 3));
    Ok(())
}

#[test]
fn a_pipeline_imputes_with_the_training_rows_only() -> Result<()> {
    // The first fold tests on rows 0 and 1, so it must fill the missing value
    // in row 1 with the mean of rows 2 to 5, which is 5.
    let dataset = DatasetWithMissing::new(
        array![[100.0], [f64::NAN], [2.0], [4.0], [6.0], [8.0]],
        array![100.0, 5.0, 2.0, 4.0, 6.0, 8.0],
    )?;
    let folds = KFold::new(3)?.split(6)?;
    let pipeline = Pipeline::new()
        .then(SimpleImputer::mean())
        .with_estimator(LinearRegression::new());

    let scores = cross_validate(&pipeline, &dataset, &folds, mean_squared_error)?;

    assert!(scores.scores()[0] < 1e-18);
    let model = pipeline.fit(&dataset)?;
    assert_eq!(model.predict(array![[f64::NAN]].view())?.len(), 1);
    Ok(())
}

#[test]
fn a_pipeline_without_an_imputer_rejects_missing_values() -> Result<()> {
    let pipeline = Pipeline::new().with_estimator(LinearRegression::new());
    assert!(matches!(
        pipeline.fit(&regression()?).err(),
        Some(MlError::NonFiniteFeature { .. })
    ));
    Ok(())
}

#[test]
fn classifiers_cross_validate_with_missing_values() -> Result<()> {
    let (records, _) = regression()?.into_parts();
    let targets = Array1::from_shape_fn(ROWS, |row| u8::from(row % 2 == 0));
    let dataset = DatasetWithMissing::new(records, targets)?;
    let folds = StratifiedKFold::new(3)?.split(&dataset.targets().to_vec())?;
    let classifier = HistGradientBoostingClassifier::new()
        .with_max_iterations(5)?
        .with_min_samples_leaf(2)?;
    let accuracy = |actual: ArrayView1<'_, u8>, predicted: ArrayView1<'_, u8>| {
        machlearn::accuracy_score(actual, predicted)
    };

    let scores = cross_validate(&classifier, &dataset, &folds, accuracy)?;

    assert_eq!(scores.scores().len(), 3);
    Ok(())
}

#[test]
fn complete_datasets_still_work() -> Result<()> {
    let dataset = Dataset::new(
        array![[1.0], [2.0], [3.0], [4.0]],
        array![2.0, 4.0, 6.0, 8.0],
    )?;
    let folds = KFold::new(2)?.split(4)?;
    let scores = cross_validate(
        &LinearRegression::new(),
        &dataset,
        &folds,
        mean_squared_error,
    )?;
    assert!(scores.mean() < 1e-18);
    Ok(())
}
