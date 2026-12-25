let raw = array![[1.0, f64::NAN], [3.0, 2.0], [5.0, 4.0]];

let imputer = SimpleImputer::mean().fit(raw.view())?;
let dataset = Dataset::new(imputer.transform(raw.view())?, array![0, 1, 1])?;
