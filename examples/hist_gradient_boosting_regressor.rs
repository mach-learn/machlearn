//! Histogram-based gradient boosting on records with missing values, stopping
//! once held-out rows stop improving.

use machlearn::{EarlyStopping, HistGradientBoostingRegressor, Result};
use ndarray::{Array1, Array2, array};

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

    let model = HistGradientBoostingRegressor::new()
        .with_max_iterations(500)?
        .with_early_stopping(Some(EarlyStopping::new()))
        .fit_with_missing(records.view(), targets.view())?;
    let queries = array![[10.0], [90.0], [f64::NAN]];

    println!("predictions: {:?}", model.predict(queries.view())?);
    println!("iterations: {} of 500", model.n_iterations());
    Ok(())
}
