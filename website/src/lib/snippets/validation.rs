use machlearn::{KFold, LinearRegression, cross_validate, r2_score};

let folds = KFold::new(5)?.with_shuffle(true).split(dataset.n_samples())?;
let scores = cross_validate(&LinearRegression::new(), &dataset, &folds, r2_score)?;

println!("R²: {:.3} ± {:.3}", scores.mean(), scores.standard_deviation());
