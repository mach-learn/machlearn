//! Integration tests for optional parallel random-forest training.

#![cfg(feature = "parallel")]

use machlearn::{Dataset, RandomForestClassifier, RandomForestRegressor};
use ndarray::{Array1, Array2};
use rayon::ThreadPoolBuilder;

fn records() -> Array2<f64> {
    Array2::from_shape_fn((120, 5), |(row, column)| {
        f64::from(u32::try_from((row * (7 + 4 * column) + column) % 53).unwrap())
    })
}

#[test]
fn forests_do_not_depend_on_the_thread_count() {
    let records = records();
    let targets: Array1<f64> = records.rows().into_iter().map(|r| r[0] * r[1]).collect();
    let labels = targets.mapv(|target| target > 600.0);
    let regression = Dataset::new(records.clone(), targets).unwrap();
    let classification = Dataset::new(records, labels).unwrap();
    let fit = |threads: usize| {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            (
                RandomForestRegressor::new().fit(&regression).unwrap(),
                RandomForestClassifier::new().fit(&classification).unwrap(),
            )
        })
    };

    let single_threaded = fit(1);

    assert_eq!(fit(2), single_threaded);
    assert_eq!(fit(4), single_threaded);
}
