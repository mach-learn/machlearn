let pipeline = Pipeline::new()
    .then(StandardScaler::default())
    .with_estimator(LinearRegression::new());

let fitted = pipeline.fit(&train)?;
let predictions = fitted.predict(test.records())?;
