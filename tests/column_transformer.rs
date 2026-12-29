//! Integration tests for column transformers.

use machlearn::{
    ColumnTransformer, Dataset, DatasetWithMissing, FittedTransformer, KFold, LinearRegression,
    MinMaxScaler, MlError, Pipeline, Remainder, Result, SimpleImputer, StandardScaler,
    TransformerEstimator, cross_validate, r2_score,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, array};

#[test]
fn output_follows_transformer_order_then_the_remainder() {
    let records = array![[1.0, 5.0, 10.0, 7.0], [3.0, 6.0, 30.0, 9.0]];
    let fitted = ColumnTransformer::new()
        .with_columns([2], MinMaxScaler::default())
        .with_columns([0], StandardScaler::default())
        .with_remainder(Remainder::Passthrough)
        .fit(records.view())
        .unwrap();

    assert_eq!(fitted.len(), 2);
    assert_eq!(fitted.n_features(), 4);
    assert_eq!(fitted.remainder_columns(), [1, 3]);
    assert_eq!(
        fitted.transform(records.view()).unwrap(),
        array![[0.0, -1.0, 5.0, 7.0], [1.0, 1.0, 6.0, 9.0]]
    );
}

#[test]
fn unselected_columns_are_dropped_by_default_and_may_hold_anything() {
    let records = array![[1.0, f64::NAN], [3.0, f64::INFINITY]];
    let fitted = ColumnTransformer::new()
        .with_columns([0], StandardScaler::default())
        .fit(records.view())
        .unwrap();

    assert_eq!(
        fitted.transform(records.view()).unwrap(),
        array![[-1.0], [1.0]]
    );
}

#[test]
fn fitting_uses_only_the_training_matrix() {
    let fitted = ColumnTransformer::new()
        .with_columns([0], MinMaxScaler::default())
        .fit(array![[0.0], [10.0]].view())
        .unwrap();

    assert_eq!(
        fitted.transform(array![[20.0]].view()).unwrap(),
        array![[2.0]]
    );
}

#[test]
fn a_column_may_be_used_by_several_transformers() {
    let records = array![[1.0], [3.0]];
    let fitted = ColumnTransformer::new()
        .with_columns([0], StandardScaler::default())
        .with_columns([0], MinMaxScaler::default())
        .with_remainder(Remainder::Passthrough)
        .fit(records.view())
        .unwrap();

    assert_eq!(
        fitted.transform(records.view()).unwrap(),
        array![[-1.0, 0.0], [1.0, 1.0]]
    );
}

#[test]
fn a_later_step_can_fill_passed_through_missing_values() {
    let records = array![[1.0, 2.0], [3.0, f64::NAN], [5.0, 4.0]];
    let fitted = Pipeline::new()
        .then(
            ColumnTransformer::new()
                .with_columns([0], MinMaxScaler::default())
                .with_remainder(Remainder::Passthrough),
        )
        .then(SimpleImputer::mean())
        .fit(records.view())
        .unwrap();

    assert_eq!(
        fitted.transform(records.view()).unwrap(),
        array![[0.0, 2.0], [0.5, 3.0], [1.0, 4.0]]
    );
}

#[test]
fn rejects_invalid_selections() {
    let records = array![[1.0, 2.0]];
    let error = |transformer: ColumnTransformer| transformer.fit(records.view()).err().unwrap();

    assert_eq!(
        error(ColumnTransformer::new().with_columns([], StandardScaler::default())),
        MlError::EmptyColumnSelection
    );
    assert_eq!(
        error(ColumnTransformer::new().with_columns([2], StandardScaler::default())),
        MlError::ColumnOutOfRange {
            column: 2,
            feature_count: 2
        }
    );
    assert_eq!(error(ColumnTransformer::new()), MlError::EmptyFeatures);
}

#[test]
fn errors_name_the_column_of_the_whole_input() {
    let transformer = ColumnTransformer::new().with_columns([1], StandardScaler::default());
    let expected = MlError::NonFiniteFeature { row: 0, column: 1 };
    let missing = array![[1.0, f64::NAN]];

    assert_eq!(transformer.fit(missing.view()).err().unwrap(), expected);

    let fitted = transformer.fit(array![[1.0, 2.0]].view()).unwrap();
    assert_eq!(fitted.transform(missing.view()).unwrap_err(), expected);
}

#[test]
fn transform_rejects_a_different_feature_count_and_infinite_remainders() {
    let fitted = ColumnTransformer::new()
        .with_columns([0], StandardScaler::default())
        .with_remainder(Remainder::Passthrough)
        .fit(array![[1.0, 2.0]].view())
        .unwrap();

    assert_eq!(
        fitted.transform(array![[1.0]].view()).unwrap_err(),
        MlError::MismatchedFeatureCount {
            expected: 2,
            actual: 1
        }
    );
    assert_eq!(
        fitted
            .transform(array![[1.0, f64::INFINITY]].view())
            .unwrap_err(),
        MlError::InfiniteFeature { row: 0, column: 1 }
    );
}

/// Returns only the first row, which a transformer must not do.
struct FirstRow;

impl TransformerEstimator for FirstRow {
    fn fit(&self, _records: ArrayView2<'_, f64>) -> Result<Box<dyn FittedTransformer>> {
        Ok(Box::new(Self))
    }
}

impl FittedTransformer for FirstRow {
    fn transform(&self, records: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        Ok(records.select(Axis(0), &[0]))
    }
}

#[test]
fn rejects_a_transformer_that_changes_the_row_count() {
    let records = array![[1.0], [2.0]];
    let fitted = ColumnTransformer::new()
        .with_columns([0], FirstRow)
        .fit(records.view())
        .unwrap();

    assert_eq!(
        fitted.transform(records.view()).unwrap_err(),
        MlError::MismatchedTransformedRows {
            expected: 2,
            actual: 1
        }
    );
}

#[test]
fn imputes_inside_cross_validation_folds() {
    let records = Array2::from_shape_fn((12, 2), |(row, column)| {
        let value = f64::from(u8::try_from(row).unwrap());
        match (row, column) {
            (4, 0) => f64::NAN,
            (_, 0) => value,
            _ => value * value,
        }
    });
    let targets = Array1::from_iter((0..12).map(f64::from));
    let data = DatasetWithMissing::new(records, targets).unwrap();
    let pipeline = Pipeline::new()
        .then(
            ColumnTransformer::new()
                .with_columns([0], SimpleImputer::median())
                .with_columns([1], StandardScaler::default()),
        )
        .with_estimator(LinearRegression::default());

    let folds = KFold::new(3).unwrap();
    let scores = cross_validate(
        &pipeline,
        &data,
        &folds.split(data.n_samples()).unwrap(),
        r2_score,
    )
    .unwrap();

    assert_eq!(scores.scores().len(), 3);

    // The same pipeline fits a complete dataset.
    let complete = Dataset::new(
        array![[1.0, 2.0], [2.0, 3.0], [3.0, 5.0]],
        array![1.0, 2.0, 3.0],
    );
    assert!(pipeline.fit(&complete.unwrap()).is_ok());
}
