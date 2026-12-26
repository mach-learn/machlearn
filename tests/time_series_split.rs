//! Integration tests for time-ordered cross-validation folds.

use machlearn::{
    Dataset, Fold, LinearRegression, MlError, TimeSeriesSplit, cross_validate, learning_curve,
    mean_squared_error,
};
use ndarray::{Array1, Array2};

fn ranges(folds: &[Fold]) -> Vec<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    folds
        .iter()
        .map(|fold| {
            (
                fold.train_indices().to_vec(),
                fold.test_indices().to_vec(),
                fold.unused_indices().to_vec(),
            )
        })
        .collect()
}

#[test]
fn trains_on_everything_before_the_test_rows() {
    let folds = TimeSeriesSplit::new(3).unwrap().split(9).unwrap();
    // Two test rows per fold; the remainder goes to the first training set.
    assert_eq!(
        ranges(&folds),
        [
            (vec![0, 1, 2], vec![3, 4], vec![5, 6, 7, 8]),
            (vec![0, 1, 2, 3, 4], vec![5, 6], vec![7, 8]),
            (vec![0, 1, 2, 3, 4, 5, 6], vec![7, 8], vec![]),
        ]
    );
}

#[test]
fn supports_a_gap_a_sliding_window_and_a_fixed_test_size() {
    let splitter = TimeSeriesSplit::new(2)
        .unwrap()
        .with_max_train_size(Some(3))
        .unwrap()
        .with_test_size(Some(1))
        .unwrap()
        .with_gap(2);
    assert_eq!(
        ranges(&splitter.split(8).unwrap()),
        [
            (vec![1, 2, 3], vec![6], vec![0, 4, 5, 7]),
            (vec![2, 3, 4], vec![7], vec![0, 1, 5, 6]),
        ]
    );
    assert_eq!(splitter.n_splits(), 2);
    assert_eq!(splitter.max_train_size(), Some(3));
    assert_eq!(splitter.test_size(), Some(1));
    assert_eq!(splitter.gap(), 2);
}

#[test]
fn folds_work_with_model_selection() {
    let records = Array2::from_shape_fn((12, 1), |(row, _)| f64::from(u8::try_from(row).unwrap()));
    let targets = Array1::from_shape_fn(12, |row| f64::from(u8::try_from(row).unwrap()) * 2.0);
    let dataset = Dataset::new(records, targets).unwrap();
    let folds = TimeSeriesSplit::new(3).unwrap().split(12).unwrap();
    let model = LinearRegression::new();
    let scores = cross_validate(&model, &dataset, &folds, mean_squared_error).unwrap();
    assert_eq!(scores.scores().len(), 3);
    assert!(scores.mean() < 1e-12);
    assert!(learning_curve(&model, &[2, 3], &dataset, &folds, mean_squared_error).is_ok());

    // Folds made for another number of rows are still caught.
    let folds = TimeSeriesSplit::new(3).unwrap().split(8).unwrap();
    assert_eq!(
        cross_validate(&model, &dataset, &folds, mean_squared_error),
        Err(MlError::InvalidFoldPartition { fold_index: 0 })
    );
}

#[test]
fn rejects_invalid_configurations() {
    assert_eq!(
        TimeSeriesSplit::new(1).unwrap_err(),
        MlError::InvalidFoldCount { n_splits: 1 }
    );
    let splitter = TimeSeriesSplit::new(3).unwrap();
    assert_eq!(
        splitter.with_test_size(Some(0)).unwrap_err(),
        MlError::InvalidFoldSize(0)
    );
    assert_eq!(
        splitter.with_max_train_size(Some(0)).unwrap_err(),
        MlError::InvalidFoldSize(0)
    );
}

#[test]
fn needs_a_training_row_in_the_first_fold() {
    let splitter = TimeSeriesSplit::new(3).unwrap();
    assert_eq!(splitter.split(4).unwrap()[0].train_indices(), [0]);
    for (splitter, n_samples, required) in [
        (splitter, 3, 4),
        (splitter, 0, 4),
        (splitter.with_gap(2), 5, 6),
        (splitter.with_test_size(Some(3)).unwrap(), 9, 10),
        (splitter.with_gap(usize::MAX), 9, usize::MAX),
    ] {
        assert_eq!(
            splitter.split(n_samples),
            Err(MlError::InsufficientSamples {
                required,
                actual: n_samples
            })
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn folds_saved_without_unused_rows_still_load() {
    let fold: Fold = serde_json::from_str(r#"{"train_indices":[0,1],"test_indices":[2]}"#).unwrap();
    assert_eq!(fold.test_indices(), [2]);
    assert_eq!(fold.unused_indices(), [0_usize; 0]);
}
