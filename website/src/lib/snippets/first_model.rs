use machlearn::{
    Dataset, LinearRegression, SplitOptions, mean_absolute_error, train_test_split,
};
use ndarray::array;

fn main() -> machlearn::Result<()> {
    let dataset = Dataset::new(
        array![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]],
        array![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    )?;

    let (train, test) =
        train_test_split(&dataset, SplitOptions::default().with_seed(7))?;

    let model = LinearRegression::new().fit(&train)?;
    let predictions = model.predict(test.records())?;

    let error = mean_absolute_error(test.targets(), predictions.view())?;
    println!("mean absolute error: {error:.3}");
    Ok(())
}
