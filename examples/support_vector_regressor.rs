//! Fitting a curve with epsilon-support vector regression.

use machlearn::{Dataset, Result, SupportVectorRegressor};
use ndarray::{Array1, Array2};

fn main() -> Result<()> {
    let records = Array2::from_shape_fn((25, 1), |(row, _)| {
        f64::from(u8::try_from(row).unwrap_or(0)) / 4.0
    });
    let targets: Array1<f64> = records.column(0).mapv(f64::sin);
    let dataset = Dataset::new(records, targets)?;

    let model = SupportVectorRegressor::new()
        .with_c(10.0)?
        // Errors smaller than this cost nothing.
        .with_epsilon(0.05)?
        .fit(&dataset)?;

    let queries = Array2::from_shape_vec((2, 1), vec![1.6, 4.7]).unwrap_or_default();
    println!("predictions: {:?}", model.predict(queries.view())?);
    println!("support vectors: {} of 25", model.support_indices().len());
    Ok(())
}
