//! Runs the `iris_classification` example's exact configuration for several
//! seeds and records which flowers were held out and what was predicted.

use machlearn::{
    Dataset, RandomForestClassifier, SplitOptions, accuracy_score, dataset_from_csv_path,
    train_test_split,
};
use serde_json::json;

const SEEDS: u64 = 10;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let dataset: Dataset<String> =
        dataset_from_csv_path(format!("{root}/examples/data/iris.csv"), true, 4)?;

    // Same records, but the target is the row index: splitting this with the
    // same seed reveals which rows were held out.
    let indexed = Dataset::new(
        dataset.records().to_owned(),
        (0..dataset.n_samples()).collect::<Vec<usize>>().into(),
    )?;

    let mut runs = Vec::new();
    for seed in 0..SEEDS {
        let options = SplitOptions::new(0.3).with_seed(seed);
        let (train, test) = train_test_split(&dataset, options)?;
        let (_, test_rows) = train_test_split(&indexed, options)?;
        let model = RandomForestClassifier::new()
            .with_n_estimators(100)?
            .with_seed(seed)
            .fit(&train)?;
        let predictions = model.predict(test.records())?;
        runs.push(json!({
            "seed": seed,
            "accuracy": accuracy_score(test.targets(), predictions.view())?,
            "heldOut": test_rows.targets().to_vec(),
            "predicted": predictions.to_vec(),
        }));
    }

    let flowers: Vec<_> = dataset
        .records()
        .rows()
        .into_iter()
        .zip(dataset.targets())
        .map(|(row, species)| json!({ "x": row[2], "y": row[3], "species": species }))
        .collect();

    std::fs::write(
        format!("{root}/website/src/lib/data/iris-runs.json"),
        serde_json::to_string(&json!({ "flowers": flowers, "runs": runs }))?,
    )?;
    Ok(())
}
