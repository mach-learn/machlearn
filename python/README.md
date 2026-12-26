# mach_learn

Published on PyPI as `machlearn-rs` and imported as `mach_learn`.

Python (PyO3) bindings for the [MachLearn](https://github.com/mach-learn/machlearn) Rust machine-learning
library. It exposes:

- `Dataset`, `train_test_split`
- `LinearRegression`, `KMeans` (the original starter pair: one regression,
  one clustering estimator)
- `LogisticRegression`, `StandardScaler`, `accuracy_score`,
  `mean_squared_error`, `r2_score` — enough for a full
  load → scale → fit → predict → evaluate binary classification workflow
  (see the example below)
- `DecisionTreeRegressor`/`Classifier`, `RandomForestRegressor`/`Classifier`
  — tree-based estimators, following the same `Dataset`-for-regression /
  raw-integer-array-for-classification split as `LinearRegression`/
  `LogisticRegression`
- `KNeighborsRegressor`/`Classifier`, `GaussianNaiveBayes` — same split
  again; `GaussianNaiveBayes` supports any number of classes (unlike the
  binary-only `LogisticRegression`), exposing `.classes`/`.predict_proba`
- `RidgeRegression`, `LassoRegression`, `ElasticNetRegression` (all
  `Dataset`-based, like `LinearRegression`), and
  `LinearDiscriminantAnalysis` (raw-array-based, multi-class, like
  `GaussianNaiveBayes`)
- `GradientBoostingRegressor` (`Dataset`-based), `GradientBoostingClassifier`
  and `AdaBoostClassifier` (raw-array-based, binary, like
  `LogisticRegression`), and `MulticlassGradientBoostingClassifier` (three or
  more classes, with a numpy `.classes` array like `GaussianNaiveBayes`)
- `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier` (two or
  more classes). Both accept `NaN` as a missing value. The regressor's `fit`
  takes a `Dataset`, or `records` and `targets` when values are missing, since a
  `Dataset` cannot hold `NaN`. Cross-validation and the searches build a
  `Dataset`, so they need records without missing values
- `MulticlassLogisticRegression` (one-vs-rest, three or more classes, with one
  row of `.coefficients` and one of `.intercepts` per class)
- `DBSCAN` (no `predict` for new points — only `.labels()` for the fitted
  rows, with noise encoded as `-1`), `GaussianMixture`, and `PCA`
- `MultinomialNaiveBayes` and `BernoulliNaiveBayes` (same multi-class,
  raw-array pattern as `GaussianNaiveBayes`)
- `SimpleImputer` (`.mean()`/`.median()`/`.constant()` static constructors,
  matching the Rust API's own shape — there is no `SimpleImputer()`),
  `PolynomialFeatures`, `LabelEncoder`, and `OneHotEncoder`.
  `LabelEncoder`/`OneHotEncoder` take a Python `list[str]` rather than a
  numpy array: labels are categorical values, not features, and
  `Vec<String>` converts directly from `list[str]` without needing numpy's
  less ergonomic string-array support.
- `MinMaxScaler`, and the feature selectors `VarianceThreshold` and
  `SelectKBest` (`score_func` is `"f_classif"` or `"f_regression"`, which are
  also available as functions)
- `Pipeline(steps, estimator=None)` — transformers applied in order, then an
  optional estimator (see the example below)
- `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, and
  `confusion_matrix` (returns `(counts, classes)` rather than a wrapper
  class)
- `root_mean_squared_error`, `mean_absolute_error`, `binary_log_loss`,
  `multiclass_log_loss`, `roc_auc_score_ovr`, and `classification_report`
  (per-class arrays, plus `.accuracy`)
- `KFold`/`StratifiedKFold` — `.split(...)` returns
  `[(train_indices, test_indices), ...]`. So do `GroupKFold`, given each row's
  group, and `TimeSeriesSplit`, for rows in time order
- `cross_validate`, `grid_search`, `randomized_search`, `learning_curve`,
  `validation_curve`, and `permutation_importance` (see
  [Model selection](#model-selection))

The linear, tree, forest, boosting, and Naive Bayes estimators accept
scikit-learn's `sample_weight` argument in `fit`, and every metric accepts it
too. All of those classifiers except Naive Bayes also accept
`class_weight="balanced"` in the constructor. A dictionary of class weights is
not supported; pass the equivalent `sample_weight` array instead.

`LogisticRegression.fit` takes raw `records`/`targets` arrays rather than a
`Dataset`, because `machlearn::LogisticRegression::fit` requires a label
type implementing `Ord` (for a deterministic negative/positive class
order), which `f64` — the label type `Dataset` is bound to here — does not
implement (`NaN` breaks a total order). Integer labels sidestep that
without introducing a second public `Dataset` type in this phase.

Every estimator, transformer, metric, and model-selection function in the Rust
crate is bound, with all of its options and most of its
[fitted results](#fitted-results). Not available from Python are
`decision_function`, `GaussianMixture`'s per-row log-likelihoods,
`StandardScaler`'s inverse transform, the coefficients of
`LinearDiscriminantAnalysis`, the convergence reports of the linear models,
model saving, and CSV and Arrow loading.

## Estimator options

These options are keyword-only, and their defaults are the Rust ones:

| Estimators | Options |
| --- | --- |
| Decision trees, random forests, boosting | `min_samples_split`, `min_samples_leaf` |
| Histogram boosting | `max_depth`, `min_samples_leaf`, `l2_regularization`, `max_bins`, `early_stopping`, `validation_fraction`, `patience`, `tolerance`, `seed` |
| Random forests | `max_features` (`None` for all, `"sqrt"`, `"log2"`, or a count), `seed` |
| `AdaBoostClassifier` | `max_depth` |
| `LogisticRegression` | `alpha` (L2 penalty), `max_iterations`, `tolerance` |
| `MulticlassLogisticRegression`, `LassoRegression`, `ElasticNetRegression` | `max_iterations`, `tolerance` |
| `KMeans` | `init` (`"k-means++"` or `"random"`), `max_iterations`, `tolerance`, `seed` |
| `GaussianMixture` | `max_iterations`, `tolerance`, `reg_covar`, `seed` |
| `KNeighborsRegressor`, `KNeighborsClassifier` | `weights` (`"uniform"` or `"distance"`) |
| `GaussianNaiveBayes` | `var_smoothing` |

`precision_score`, `recall_score`, and `f1_score` take `average` (`"macro"`,
`"weighted"`, or `"micro"`) and `zero_division` (`0`, `1`, or `"error"`).
`classification_report` takes `zero_division`. The default average is
`"macro"`, also for two classes, where scikit-learn's default scores only the
positive class.

Fitted decision trees and random forests have a `feature_importances` array
that sums to one. Boosting models don't; use `permutation_importance`, which
works with any model.

## Fitted results

After `fit`, these are available as attributes. Reading one earlier raises
`RuntimeError`.

| Estimators | Attributes |
| --- | --- |
| `DecisionTreeClassifier`, `RandomForestClassifier` | `classes` |
| `HistGradientBoostingRegressor`, `HistGradientBoostingClassifier` | `n_iterations`, `training_losses`, `validation_losses`, and the classifier's `classes` |
| `KMeans` | `centroids`, `inertia`, `n_iterations`, `converged` |
| `GaussianMixture` | `weights`, `means`, `covariances`, `log_likelihood` (average per row), `n_iterations`, `converged` |
| `PCA` | `components`, `mean`, `explained_variance`, `explained_variance_ratio` |
| `StandardScaler` | `mean`, `scale` |
| `GaussianNaiveBayes` | `classes`, `class_priors`, `means`, `variances` |
| `MultinomialNaiveBayes`, `BernoulliNaiveBayes` | `classes`, `class_priors`, `feature_log_prob` |

Arrays with one entry per class follow the order of `classes`, as do the
columns of `predict_proba`. Every classifier except `KNeighborsClassifier` has
`predict_proba`. `PCA` also has `inverse_transform`.

## Model selection

These functions run the Rust implementation, which calls back into Python to
train and score each model:

- The **estimator factory** is any callable that returns a new, untrained
  estimator, so a class works as it is. Search functions and
  `validation_curve` call it with the parameters as keyword arguments.
- The **targets** decide how an estimator is trained. Integer targets call
  `fit(records, targets)`, as the classifiers here expect. Float targets call
  `fit(Dataset(records, targets))`, as the regressors do. Your own classes work
  too if they follow the same convention.
- `cv` decides which rows each model is tested on:
  - `KFold`, for rows that are independent of each other
  - `StratifiedKFold`, to keep the class proportions in every fold
  - `GroupKFold`, when several rows belong to the same person or device. Pass
    each row's group as `groups`, and no group is in both the training and test
    rows of a fold.
  - `TimeSeriesSplit`, for rows sorted from oldest to newest. Every fold trains
    only on rows before its test rows.
- The **scorer** is called with `(actual, predicted)`, so most metrics here
  work directly.
- With `probabilities=True`, the scorer is called with
  `(actual, probabilities, classes)` instead, so classifiers can be compared by
  ROC AUC or log loss. `roc_auc_score_ovr` and `multiclass_log_loss` work
  directly, for two classes as well as for more. This needs integer targets and
  an estimator with `predict_proba` and `classes` (or `classes_`), so
  `KNeighborsClassifier` cannot be used. Prefer `StratifiedKFold` here: log loss
  fails if a class is missing from a fold's training rows, and ROC AUC if one is
  missing from its test rows.
- `maximize` has no default, because the wrong direction would silently pick
  the worst model. Use `maximize=False` for errors and losses.
- With `sample_weight`, both `fit` and the scorer also receive a
  `sample_weight` keyword argument. The two curve functions and
  `permutation_importance` don't support weights.

Models are trained one at a time, and an exception raised by an estimator or a
scorer reaches you unchanged.

This crate is deliberately **not** a member of the main Cargo workspace at
the repository root (see the `exclude` entry in the root `Cargo.toml`):
PyO3's `extension-module` feature makes a plain `cargo test` unittest
harness binary fail to link/run, since that feature intentionally omits
linking against `libpython` (a real Python interpreter is expected to load
the module instead). Keeping this crate external means the main workspace's
`cargo build/test/clippy --workspace` commands are unaffected by that.

## Building and installing locally

Requires a Python virtualenv (or conda environment) active, and
[`maturin`](https://www.maturin.rs/) installed in it:

```bash
cd python
maturin develop --release
python3 -c "import mach_learn; print(mach_learn.LinearRegression())"
```

## Building distributable packages

```bash
cd python
maturin build --release --sdist --out dist
```

This writes a wheel and a source distribution to `python/dist/`. The wheel
uses Python's stable ABI (`abi3`), so one wheel per platform covers CPython
3.9 and later. The package version comes from `python/Cargo.toml`, and the PyPI
description from `python/PACKAGE.md`.

CI (`.github/workflows/python-wheels.yml`) builds and tests wheels for Linux
(x86_64, aarch64), macOS (Intel, Apple Silicon) and Windows (x64). Download
them from the run's `machlearn-rs-dist` artifact; nothing is published.

## Tests

The pytest suite in `tests/` exercises every bound class/function end to end
against the compiled extension — install it with `maturin develop`
first, then:

```bash
pip install maturin pytest numpy
maturin develop --release
pytest tests -v
```

CI (`.github/workflows/python.yml`) runs `cargo fmt --check`, `cargo clippy
--all-targets -- -D warnings`, and this test suite on every push/PR,
alongside the separate Rust-only workflow — this crate isn't a workspace
member, so it needed its own job rather than folding into `rust.yml`.

`cargo build`/`cargo check` from this directory also work directly (a
`.cargo/config.toml` here sets the macOS linker flag `maturin` would
otherwise apply automatically), which is useful for fast iteration without
rebuilding the wheel — but only `maturin develop`/`maturin build` produce an
actually importable module.

## Example: regression

```python
import numpy as np
import mach_learn

dataset = mach_learn.Dataset(
    np.array([[1.0], [2.0], [3.0], [4.0]]),
    np.array([10.0, 20.0, 30.0, 40.0]),
)
train, test = mach_learn.train_test_split(dataset, 0.25, seed=7)

model = mach_learn.LinearRegression()
model.fit(train)
print(model.predict(test.records))
```

## Example: classification workflow

```python
import numpy as np
import mach_learn

records = np.array([[0.1, 1.0], [0.2, 1.1], [5.0, 6.0], [5.2, 6.3]])
targets = np.array([0, 0, 1, 1], dtype=np.int64)

scaler = mach_learn.StandardScaler()
scaled = scaler.fit_transform(records)

model = mach_learn.LogisticRegression()
model.fit(scaled, targets)
predictions = model.predict(scaled)

print("accuracy:", mach_learn.accuracy_score(targets, predictions))
```

## Example: pipeline and grid search

```python
import numpy as np
import mach_learn

rng = np.random.default_rng(0)
records = rng.normal(size=(60, 3))
targets = records @ np.array([2.0, -1.0, 0.0]) + rng.normal(scale=0.3, size=60)


def make_model(alpha):
    return mach_learn.Pipeline(
        [mach_learn.StandardScaler()], mach_learn.RidgeRegression(alpha)
    )


result = mach_learn.grid_search(
    make_model,
    {"alpha": [0.01, 1.0, 100.0]},
    records,
    targets,
    mach_learn.KFold(5, shuffle=True, seed=7),
    mach_learn.r2_score,
    maximize=True,
)
print(result.best.params, result.best.mean_score)
```

The scaler is trained again inside every fold, so nothing is learned from the
test rows.

To choose a classifier by its probabilities, pass `probabilities=True`:

```python
labels = (targets > 0).astype(np.int64)

result = mach_learn.grid_search(
    mach_learn.RandomForestClassifier,
    {"max_depth": [1, 3, 5]},
    records,
    labels,
    mach_learn.StratifiedKFold(5, shuffle=True, seed=7),
    mach_learn.roc_auc_score_ovr,
    maximize=True,
    probabilities=True,
)
print(result.best.params, result.best.mean_score)
```

## Example: groups and time order

```python
import numpy as np
import mach_learn

rng = np.random.default_rng(0)
records = rng.normal(size=(60, 3))
targets = records @ np.array([2.0, -1.0, 0.0]) + rng.normal(scale=0.3, size=60)

# Five rows for each of twelve patients: test on patients not trained on.
patients = np.repeat(np.arange(12), 5)
scores = mach_learn.cross_validate(
    mach_learn.LinearRegression,
    records,
    targets,
    mach_learn.GroupKFold(4),
    mach_learn.r2_score,
    groups=patients,
)
print("new patients:", scores.mean())

# Rows in time order: test on the future, skipping two rows in between.
scores = mach_learn.cross_validate(
    mach_learn.LinearRegression,
    records,
    targets,
    mach_learn.TimeSeriesSplit(4, gap=2),
    mach_learn.r2_score,
)
print("future rows:", scores.mean())
```

## Example: manual cross-validation with KFold

```python
import numpy as np
import mach_learn

records = np.arange(9.0).reshape(9, 1)
targets = records.flatten() * 2 + 1

scores = []
for train_idx, test_idx in mach_learn.KFold(n_splits=3, shuffle=True, seed=7).split(9):
    model = mach_learn.LinearRegression()
    model.fit(mach_learn.Dataset(records[train_idx], targets[train_idx]))
    predictions = model.predict(records[test_idx])
    scores.append(mach_learn.r2_score(targets[test_idx], predictions))

print("per-fold R2:", scores)
```
