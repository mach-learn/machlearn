<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/mach-learn/machlearn/main/assets/logo.svg" alt="MachLearn" width="340" height="64">
  </picture>
</h1>

[![Rust](https://github.com/mach-learn/machlearn/actions/workflows/rust.yml/badge.svg?branch=main)](https://github.com/mach-learn/machlearn/actions/workflows/rust.yml)
[![Python](https://github.com/mach-learn/machlearn/actions/workflows/python.yml/badge.svg?branch=main)](https://github.com/mach-learn/machlearn/actions/workflows/python.yml)
[![Crates.io downloads](https://img.shields.io/crates/d/machlearn.svg)](https://crates.io/crates/machlearn)
[![Crates.io version](https://img.shields.io/crates/v/machlearn.svg)](https://crates.io/crates/machlearn)

**[Website](https://mach-learn.github.io/machlearn/)** |
**[GitHub](https://github.com/mach-learn/machlearn)** |
**[crates.io](https://crates.io/crates/machlearn)** |
**[PyPI](https://pypi.org/project/machlearn-rs/)** |
**[API docs](https://docs.rs/machlearn)**

> [!WARNING]
> MachLearn is under active development and testing. APIs may change without
> notice between versions, and it has not yet reached a stable `1.0` release.
> It is not recommended for production use.

MachLearn is an early-stage, CPU-first machine-learning library written in
Rust. The initial goal is a dependable classical machine-learning API for
dense tabular data.

Dense numerical solvers are isolated behind an internal `faer` backend; public
data and estimator APIs remain based on `ndarray` and MachLearn types.

The current foundation provides:

- a validated `Dataset` type backed by `ndarray`;
- reusable `Fit`, `Predict`, and `Transform` traits;
- deterministic train/test splitting;
- fitted standard and min-max feature scalers;
- deterministic categorical label encoding;
- explicit missing-value imputation;
- extensible sequential preprocessing pipelines;
- column transformers that preprocess different feature columns differently;
- one-hot encoding of categorical feature columns;
- regression and classification evaluation metrics;
- binary probability metrics with strict probability validation;
- deterministic balanced K-fold partitioning;
- deterministic stratified K-fold partitioning;
- group K-fold and time-series partitioning;
- independent per-fold cross-validation scoring;
- deterministic hyperparameter-grid expansion;
- deterministic cross-validated grid search and ranking;
- model selection by class probabilities, such as with ROC AUC or log loss;
- optional `serde` and deterministic Rayon model-selection and random-forest
  training features;
- ordinary least-squares linear regression backed by column-pivoted QR;
- L2-regularized ridge regression with an unpenalized intercept;
- binary logistic regression with deterministic classes and probabilities;
- support vector classification and regression with linear, RBF, polynomial,
  and sigmoid kernels;
- one-vs-rest multiclass logistic regression with normalized probabilities;
- configurable convergence reporting and stopping criteria for iterative solvers;
- k-nearest-neighbors classification and regression with uniform or distance weighting;
- Gaussian Naive Bayes classification with configurable variance smoothing;
- CART-style decision-tree classification and regression with feature importances;
- bootstrap-aggregated random forests with per-split feature subsampling;
- histogram-based gradient boosting for regression and classification, with
  missing values and early stopping;
- sample weights for linear models, trees, forests, boosting, Naive Bayes, the
  evaluation metrics, cross-validation, and hyperparameter search, plus
  balanced class weights for all of those classifiers except Naive Bayes;
- k-means clustering with k-means++ or random initialization;
- principal component analysis with explained-variance reporting;
- a versioned model-serialization envelope, and optional CSV and Arrow `RecordBatch` dataset loading.

## Example

```rust
use machlearn::{Dataset, SplitOptions, train_test_split};
use ndarray::array;

let dataset = Dataset::new(
    array![[1.0], [2.0], [3.0], [4.0]],
    array![10.0, 20.0, 30.0, 40.0],
)?;

let (train, test) = train_test_split(
    &dataset,
    SplitOptions::default().with_seed(7),
)?;

assert_eq!(train.n_samples() + test.n_samples(), 4);
# Ok::<(), machlearn::MlError>(())
```

## Development

```text
cargo test --all-features
cargo clippy --all-targets --all-features -- -D warnings
cargo fmt --check
```

Property-based tests for cross-cutting numerical invariants (scaler
centering, split completeness, metric bounds, PCA orthonormality, and more)
live in `tests/property_invariants.rs`.

Benchmarks for representative fit/predict paths live in `benches/estimators.rs`:

```text
cargo bench
cargo bench -- --save-baseline before
# ...make a change...
cargo bench -- --baseline before
```

The crate is published on [crates.io](https://crates.io/crates/machlearn), and
the Python bindings on [PyPI](https://pypi.org/project/machlearn-rs/). The
public API may still change between versions. Changes in each release are
listed in `CHANGELOG.md`.

Development progress and pending milestones are maintained in `TODO.md`.

## Missing-value policy

`NaN` is the only supported missing-value marker. `Dataset`, scalers, and most
model inputs reject it; first fit and apply `SimpleImputer` to raw arrays. The
exception is `HistGradientBoostingRegressor` and
`HistGradientBoostingClassifier`, which learn from missing values through
`fit_with_missing` and accept them when predicting.

To split, cross-validate, or search over such data, use `DatasetWithMissing`,
which keeps `NaN`. Histogram gradient boosting can be fitted on it directly,
and a `Pipeline` that starts with `SimpleImputer` imputes inside each fold, so
no test row influences the fill values. See the
`cross_validation_with_missing_values` example.
Positive and negative infinity are invalid everywhere. Mean, median, and finite
constant imputation strategies are available.

`arrays_from_record_batch` (under the `arrow` feature) maps Arrow null cells
to `NaN` for the same reason: it returns raw arrays rather than a `Dataset`,
so nulls can be imputed with `SimpleImputer` before constructing one.

## More examples

Runnable examples for datasets, splitting, preprocessing, every estimator,
custom models, serialization, CSV loading, and parallel batches are indexed
in `examples/README.md`. For two complete, worked examples on real
(non-synthetic) datasets — classifying Iris flower species and predicting
car fuel economy — see the [project page](https://mach-learn.github.io/machlearn/).

```text
cargo run --example dataset
cargo run --example standard_scaler
cargo test --examples --all-features
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
