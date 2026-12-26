//! Histogram-based gradient boosting of three classes, with missing values.

use machlearn::{HistGradientBoostingClassifier, Result};
use ndarray::array;

fn main() -> Result<()> {
    let records = array![
        [1.0, 7.0],
        [2.0, f64::NAN],
        [3.0, 6.0],
        [6.0, 1.0],
        [7.0, f64::NAN],
        [8.0, 2.0],
        [f64::NAN, 9.0],
        [f64::NAN, 8.0],
        [f64::NAN, 9.5],
    ];
    let targets = array![
        "low", "low", "low", "high", "high", "high", "unknown", "unknown", "unknown"
    ];
    // Leaves hold at least 20 rows by default, too many for nine.
    let model = HistGradientBoostingClassifier::new()
        .with_min_samples_leaf(1)?
        .fit_with_missing(records.view(), targets.view())?;
    let queries = array![[2.5, 6.5], [7.5, f64::NAN], [f64::NAN, 8.5]];

    println!("classes: {:?}", model.classes());
    println!("predictions: {:?}", model.predict(queries.view())?);
    println!(
        "probabilities: {:?}",
        model.predict_probabilities(queries.view())?
    );
    Ok(())
}
