//! Integration tests for group K-fold partitioning.

use machlearn::{
    Dataset, GroupKFold, LinearRegression, MlError, cross_validate, mean_squared_error,
};
use ndarray::{Array1, Array2};

#[test]
fn assigns_the_largest_groups_first() {
    let groups = ["b", "a", "b", "c", "b", "d", "a", "b", "c", "d"];
    let folds = GroupKFold::new(2).unwrap().split(&groups).unwrap();

    // Sizes: b 4, then a, c, and d with 2 each.
    assert_eq!(folds[0].test_indices(), [0, 2, 4, 5, 7, 9]);
    assert_eq!(folds[1].test_indices(), [1, 3, 6, 8]);
    assert_eq!(folds[0].train_indices(), folds[1].test_indices());
    assert_eq!(folds[1].train_indices(), folds[0].test_indices());
    assert!(folds.iter().all(|fold| fold.unused_indices().is_empty()));
}

#[test]
fn one_group_per_fold_leaves_one_group_out() {
    let groups = [3, 1, 2, 1, 3];
    let folds = GroupKFold::new(3).unwrap().split(&groups).unwrap();
    let test: Vec<_> = folds.iter().map(machlearn::Fold::test_indices).collect();
    assert_eq!(test, [&[1, 3][..], &[0, 4], &[2]]);
}

#[test]
fn folds_work_with_cross_validation() {
    let records = Array2::from_shape_fn((12, 1), |(row, _)| f64::from(u8::try_from(row).unwrap()));
    let targets = Array1::from_shape_fn(12, |row| f64::from(u8::try_from(row).unwrap()) * 2.0);
    let dataset = Dataset::new(records, targets).unwrap();
    let groups: Vec<_> = (0..12).map(|row| row % 5).collect();
    let folds = GroupKFold::new(3).unwrap().split(&groups).unwrap();
    let scores = cross_validate(
        &LinearRegression::new(),
        &dataset,
        &folds,
        mean_squared_error,
    )
    .unwrap();
    assert_eq!(scores.scores().len(), 3);
    assert!(scores.mean() < 1e-12);
}

#[test]
fn rejects_invalid_configurations() {
    assert_eq!(GroupKFold::new(3).unwrap().n_splits(), 3);
    assert_eq!(
        GroupKFold::new(1).unwrap_err(),
        MlError::InvalidFoldCount { n_splits: 1 }
    );
    assert_eq!(
        GroupKFold::new(3).unwrap().split(&[1, 1, 2, 2]),
        Err(MlError::InsufficientGroups {
            required: 3,
            actual: 2
        })
    );
    assert!(GroupKFold::new(2).unwrap().split::<i32>(&[]).is_err());
}
