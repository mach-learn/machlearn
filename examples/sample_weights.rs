//! Making some rows or classes count for more during training.

use machlearn::{
    ClassWeight, Dataset, LinearRegression, LogisticRegression, Result, StratifiedKFold,
    accuracy_score, accuracy_score_with_weights, cross_validate_with_weights,
    sample_weights_by_class,
};
use ndarray::array;

fn main() -> Result<()> {
    // The last reading is unreliable, so it gets very little weight.
    let readings = Dataset::new(
        array![[1.0], [2.0], [3.0], [4.0]],
        array![2.0, 4.0, 6.0, 20.0],
    )?;
    let trust = array![1.0, 1.0, 1.0, 0.01];
    let plain = LinearRegression::new().fit(&readings)?;
    let weighted = LinearRegression::new().fit_weighted(&readings, trust.view())?;
    println!("slope without weights: {:.3}", plain.coefficients()[0]);
    println!("slope with weights: {:.3}", weighted.coefficients()[0]);

    // Fraud is rare, so an unweighted model leans towards "ok".
    let payments = Dataset::new(
        array![
            [0.0],
            [0.5],
            [1.0],
            [1.5],
            [2.0],
            [2.5],
            [3.0],
            [2.2],
            [3.5]
        ],
        array!["ok", "ok", "ok", "ok", "ok", "ok", "ok", "fraud", "fraud"],
    )?;
    let borderline = array![[2.6]];
    let uniform = LogisticRegression::new().fit(&payments)?;
    let balanced = LogisticRegression::new()
        .with_class_weight(ClassWeight::Balanced)
        .fit(&payments)?;
    println!("without: {:?}", uniform.predict(borderline.view())?);
    println!("balanced: {:?}", balanced.predict(borderline.view())?);

    // Any other class weights can be turned into sample weights.
    let custom = sample_weights_by_class(payments.targets(), |&label| {
        if label == "fraud" { 10.0 } else { 1.0 }
    });
    let model = LogisticRegression::new().fit_weighted(&payments, custom.view())?;
    println!("custom: {:?}", model.predict(borderline.view())?);

    // The same weights make a metric care more about missed fraud.
    let predicted = uniform.predict(payments.records())?;
    let plain = accuracy_score(payments.targets(), predicted.view())?;
    let weighted =
        accuracy_score_with_weights(payments.targets(), predicted.view(), custom.view())?;
    println!("accuracy: {plain:.3}, weighted: {weighted:.3}");

    // Cross-validation uses the weights both to fit and to score every fold.
    let folds = StratifiedKFold::new(2)?.split(&payments.targets().to_vec())?;
    let scores = cross_validate_with_weights(
        &LogisticRegression::new(),
        &payments,
        custom.view(),
        &folds,
        accuracy_score_with_weights,
    )?;
    println!("cross-validated weighted accuracy: {:.3}", scores.mean());
    Ok(())
}
