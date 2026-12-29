//! Cross-validation on records with missing values: a model that learns from
//! them, compared with filling them in inside each fold.

use machlearn::preprocessing::{Pipeline, SimpleImputer};
use machlearn::{
    DatasetWithMissing, HistGradientBoostingRegressor, KFold, LinearRegression, Result,
    cross_validate, mean_squared_error,
};
use ndarray::{Array1, Array2};

fn main() -> Result<()> {
    // Every tenth value is missing, and missing values go with large targets.
    let records = Array2::from_shape_fn((200, 1), |(row, _)| {
        if row % 10 == 0 {
            f64::NAN
        } else {
            f64::from(u16::try_from(row % 100).unwrap_or(0))
        }
    });
    let targets = Array1::from_shape_fn(200, |row| match row % 100 {
        value if row % 10 == 0 || value >= 50 => 10.0,
        _ => 1.0,
    });
    let dataset = DatasetWithMissing::new(records, targets)?;
    let folds = KFold::new(5)?.with_shuffle(true).split(200)?;

    let boosting = HistGradientBoostingRegressor::new();
    let imputed = Pipeline::new()
        .then(SimpleImputer::mean())
        .with_estimator(LinearRegression::new());

    let learned = cross_validate(&boosting, &dataset, &folds, mean_squared_error)?;
    let filled = cross_validate(&imputed, &dataset, &folds, mean_squared_error)?;

    println!("boosting, MSE: {:.3}", learned.mean());
    println!("mean imputation and a line, MSE: {:.3}", filled.mean());
    Ok(())
}
