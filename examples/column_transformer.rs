//! Applying different preprocessing to different columns.

use machlearn::{
    ColumnOneHotEncoder, ColumnTransformer, MinMaxScaler, Remainder, Result, SimpleImputer,
    StandardScaler,
};
use ndarray::array;

fn main() -> Result<()> {
    // Columns: age, income (with a gap), and a yes/no flag.
    let training = array![
        [25.0, 30_000.0, 0.0],
        [35.0, f64::NAN, 1.0],
        [45.0, 90_000.0, 1.0]
    ];
    let test = array![[30.0, 45_000.0, 0.0]];

    let transformer = ColumnTransformer::new()
        .with_columns([0], StandardScaler::default())
        .with_columns([1], SimpleImputer::median())
        // Keep the flag as it is; unselected columns are dropped by default.
        .with_remainder(Remainder::Passthrough);
    // Fit on training data only, then reuse what was learned for test data.
    let fitted = transformer.fit(training.view())?;

    println!("training:\n{:?}", fitted.transform(training.view())?);
    println!("test:\n{:?}", fitted.transform(test.view())?);

    // A column may be used by more than one transformer.
    let both = ColumnTransformer::new()
        .with_columns([0], StandardScaler::default())
        .with_columns([0], MinMaxScaler::default())
        .fit(training.view())?;
    println!("two views of age:\n{:?}", both.transform(training.view())?);

    // Columns: age and a city code. Each city gets its own indicator column.
    let records = array![[25.0, 2.0], [35.0, 0.0], [45.0, 1.0]];
    let encoded = ColumnTransformer::new()
        .with_columns([0], StandardScaler::default())
        // A city unseen during fitting becomes all zeros instead of an error.
        .with_columns([1], ColumnOneHotEncoder::new().with_ignore_unknown(true))
        .fit(records.view())?;
    println!("one-hot city:\n{:?}", encoded.transform(records.view())?);
    Ok(())
}
