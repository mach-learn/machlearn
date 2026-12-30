//! Integration tests for one-hot encoding of feature columns.

use machlearn::{ColumnOneHotEncoder, ColumnTransformer, MlError, Remainder, StandardScaler};
use ndarray::array;

#[test]
fn matches_scikit_learn_column_order() {
    // `sklearn.preprocessing.OneHotEncoder(sparse_output=False)` orders the
    // indicators by input column, then by ascending category.
    let records = array![[3.0, 1.0], [1.0, 2.0], [2.0, 1.0]];
    let fitted = ColumnOneHotEncoder::new().fit(records.view()).unwrap();

    assert_eq!(fitted.categories(), [vec![1.0, 2.0, 3.0], vec![1.0, 2.0]]);
    assert_eq!(fitted.n_output_columns(), 5);
    assert_eq!(
        fitted.transform(records.view()).unwrap(),
        array![
            [0.0, 0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0, 0.0]
        ]
    );
}

#[test]
fn drops_the_first_category_of_every_column() {
    let records = array![[0.0, 5.0], [1.0, 5.0]];
    let fitted = ColumnOneHotEncoder::new()
        .with_drop_first(true)
        .fit(records.view())
        .unwrap();

    // The constant second column has nothing left after dropping.
    assert_eq!(fitted.n_output_columns(), 1);
    assert_eq!(
        fitted.transform(records.view()).unwrap(),
        array![[0.0], [1.0]]
    );
}

#[test]
fn negative_zero_is_the_same_category_as_zero() {
    let fitted = ColumnOneHotEncoder::new()
        .fit(array![[-0.0], [0.0]].view())
        .unwrap();

    assert_eq!(fitted.n_output_columns(), 1);
    assert_eq!(
        fitted.transform(array![[-0.0]].view()).unwrap(),
        array![[1.0]]
    );
}

#[test]
fn unknown_categories_are_an_error_unless_ignored() {
    let training = array![[1.0], [2.0]];
    let unseen = array![[2.0], [9.0]];

    let strict = ColumnOneHotEncoder::new().fit(training.view()).unwrap();
    assert_eq!(
        strict.transform(unseen.view()).unwrap_err(),
        MlError::UnknownCategory { row: 1, column: 0 }
    );

    let lenient = ColumnOneHotEncoder::new()
        .with_ignore_unknown(true)
        .fit(training.view())
        .unwrap();
    assert_eq!(
        lenient.transform(unseen.view()).unwrap(),
        array![[0.0, 1.0], [0.0, 0.0]]
    );
}

#[test]
fn rejects_missing_values_and_a_different_feature_count() {
    let encoder = ColumnOneHotEncoder::new();
    assert_eq!(
        encoder.fit(array![[f64::NAN]].view()).unwrap_err(),
        MlError::NonFiniteFeature { row: 0, column: 0 }
    );
    assert_eq!(
        encoder
            .fit(array![[1.0]].view())
            .unwrap()
            .transform(array![[1.0, 2.0]].view())
            .unwrap_err(),
        MlError::MismatchedFeatureCount {
            expected: 1,
            actual: 2
        }
    );
}

#[test]
fn encodes_selected_columns_in_a_column_transformer() {
    let records = array![[10.0, 1.0], [30.0, 2.0]];
    let fitted = ColumnTransformer::new()
        .with_columns([1], ColumnOneHotEncoder::new())
        .with_columns([0], StandardScaler::default())
        .with_remainder(Remainder::Passthrough)
        .fit(records.view())
        .unwrap();

    assert_eq!(
        fitted.transform(records.view()).unwrap(),
        array![[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]]
    );
    // The error names the column of the whole input.
    assert_eq!(
        fitted.transform(array![[10.0, 3.0]].view()).unwrap_err(),
        MlError::UnknownCategory { row: 0, column: 1 }
    );
}
