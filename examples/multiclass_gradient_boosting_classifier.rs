//! Boosting one shallow regression tree per class and round against
//! multiclass log loss to classify three separated groups.

use machlearn::{Dataset, MulticlassGradientBoostingClassifier, Result};
use ndarray::array;

fn main() -> Result<()> {
    let dataset = Dataset::new(
        array![
            [0.0],
            [0.5],
            [1.0],
            [5.0],
            [5.5],
            [6.0],
            [10.0],
            [10.5],
            [11.0]
        ],
        array![
            "low", "low", "low", "mid", "mid", "mid", "top", "top", "top"
        ],
    )?;
    let model = MulticlassGradientBoostingClassifier::new()
        .with_n_estimators(20)?
        .with_learning_rate(0.1)?
        .fit(&dataset)?;
    let records = array![[0.7], [5.2], [12.0]];

    println!("classes: {:?}", model.classes());
    println!(
        "probabilities: {:?}",
        model.predict_probabilities(records.view())?
    );
    println!("predictions: {:?}", model.predict(records.view())?);
    println!("rounds: {}", model.n_estimators());
    Ok(())
}
