# Changelog

Changes to the Rust crates. The Python package, `machlearn-rs`, has
[its own changelog](python/CHANGELOG.md) and version number.

## 0.5.0 (2027-01-01)

### Added

- `SupportVectorClassifier` and `SupportVectorRegressor`, with linear, RBF,
  polynomial, and sigmoid kernels, sample weights, and class weights. More than
  two classes are handled one-vs-one. They do not predict probabilities.
- `MlError` variants for their options: `InvalidPenalty`, `InvalidEpsilon`,
  `InvalidGamma`, `InvalidKernelCoefficient`, and `NonFiniteKernel`.
- `ColumnTransformer`, which applies different transformers to different
  columns and drops or passes through the rest. It can be a `Pipeline` step.
- `ColumnOneHotEncoder`, which one-hot encodes the categorical columns of a
  feature matrix, for use on its own or inside a `ColumnTransformer`.
- `MlError` variants for them: `EmptyColumnSelection`, `ColumnOutOfRange`,
  `MismatchedTransformedRows`, and `UnknownCategory`.

## 0.4.0 (2026-12-29)

### Added

- `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier`, which
  bin each feature once and grow trees leaf by leaf. They are much faster than
  the other boosting estimators on large data, learn from missing values through
  `fit_with_missing`, and can stop early on held-out rows. The classifier
  handles two or more classes. With the `parallel` feature, large fits use
  several threads.
- `DatasetWithMissing`, a dataset in which `NaN` marks a missing value, and the
  `Samples` trait that it shares with `Dataset`. Splitting, cross-validation,
  both searches, the two curves, and permutation importance now accept either.
  Histogram gradient boosting can be fitted on it, and so can a pipeline that
  imputes the missing values, which then happens inside each fold.
- `MlError` variants for their options: `InvalidMaxBins`,
  `InvalidMaxLeafNodes`, `InvalidValidationFraction`, and `InvalidPatience`.

### Changed

- `train_test_split`, `weighted_rows`, `PipelineEstimator::fit`, and the
  model-selection functions are generic over `Samples`. Existing calls compile
  as before, unless they name the generic parameters explicitly.

## 0.3.0 (2026-12-26)

### Added

- Model selection by class probabilities, such as with ROC AUC or log loss. Wrap
  the classifier in `ProbabilityEstimator` and the metric in
  `probability_scorer`, or in `probability_scorer_with_weights` when there are
  sample weights. This works with cross-validation, both searches, the two
  curves, and permutation importance.
- The `PredictProbabilities` trait, implemented by every classifier that
  predicts probabilities and by pipelines that end in one.
- `GroupKFold`, which keeps the rows of each group together, and
  `TimeSeriesSplit`, which only trains on rows before the test rows.
- `Fold::unused_indices`, for rows that a fold neither trains nor tests on.

### Upgrading saved folds

- A `Fold` saved as JSON by 0.2.0 still loads. One saved with `bincode` does
  not: create the folds again with 0.3.0.

## 0.2.0 (2026-12-26)

### Added

- Sample weights: `fit_weighted` on the linear, logistic, tree, forest,
  boosting, and Naive Bayes estimators, and on `PipelineEstimator`.
- Balanced class weights: `with_class_weight(ClassWeight::Balanced)` on the
  logistic, tree, forest, and boosting classifiers. `sample_weights_by_class`
  turns custom class weights into sample weights.
- A `_with_weights` version of every evaluation metric.
- Weighted cross-validation, grid search, and randomized search, each with a
  parallel version. Custom estimators can support them by implementing the new
  `FitWeighted` trait.
- `MulticlassGradientBoostingClassifier`, for three or more classes.
- The `parallel` feature now also trains random forests on several threads.
  The result does not depend on the thread count.

### Changed

- Decision trees, and every ensemble built from them, train much faster on
  larger datasets, because split search is now linear per feature.
- Random forests give different results from 0.1.0 for the same seed, because
  each tree now has its own random stream.
- Decision trees and boosting models may differ slightly from 0.1.0 where
  several splits are equally good, because rounding now breaks those ties
  differently.
- `ConfusionMatrix`, `ClassMetrics`, and `ClassificationReport` have a second
  type parameter for their counts. It defaults to `usize`, so existing type
  annotations keep working.

### Upgrading saved models

- Fitted models saved by 0.1.0 still load, as JSON or `bincode`.
- Unfitted classifier settings saved as JSON still load. Settings saved with
  `bincode` do not, for the classifiers that gained class weights: save them
  again with 0.2.0.

## 0.1.0 (2026-08-23)

First release.
