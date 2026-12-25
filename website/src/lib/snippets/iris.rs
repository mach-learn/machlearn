let dataset: Dataset<String> =
    dataset_from_csv_path("examples/data/iris.csv", true, 4)?;

let (train, test) =
    train_test_split(&dataset, SplitOptions::new(0.3).with_seed(0))?;

let model = RandomForestClassifier::new()
    .with_n_estimators(100)?
    .with_seed(0)
    .fit(&train)?;

let predictions = model.predict(test.records())?;
let accuracy = accuracy_score(test.targets(), predictions.view())?;
