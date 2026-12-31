# Changelog

Changes to the Python package, `machlearn-rs`. The Rust crates have
[their own changelog](../CHANGELOG.md) and version number.

## 0.5.0 (2027-01-01)

### Added

- `SupportVectorClassifier` and `SupportVectorRegressor`, with linear, RBF,
  polynomial, and sigmoid kernels.
- `ColumnOneHotEncoder`, which one-hot encodes the categorical columns of a
  float array, for use on its own or inside a `ColumnTransformer`.
- `ColumnTransformer`, which applies different transformers to different
  columns and drops or passes through the rest. It can be a `Pipeline` step.

## 0.4.0 (2026-12-29)

### Added

- `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier`, with
  missing values (`NaN`) and early stopping. The regressor's `fit` takes either
  a `Dataset`, or `records` and `targets` when the records have missing values.
- `cross_validate`, `grid_search`, `randomized_search`, `learning_curve`,
  `validation_curve`, and `permutation_importance` accept records with missing
  values. Regressors are then fitted with `fit(records, targets)`.

## 0.3.0 (2026-12-26)

### Added

- `probabilities=True` for `cross_validate`, `grid_search`,
  `randomized_search`, `learning_curve`, `validation_curve`, and
  `permutation_importance`. The scorer then receives class probabilities, so
  models can be compared by ROC AUC or log loss.
- `classes` for a `Pipeline` that ends in a classifier.
- `GroupKFold`, which keeps related rows together, with a `groups` argument for
  the cross-validation, search, and curve functions.
- `TimeSeriesSplit`, which only trains on rows before the test rows.
- Every estimator option in the Rust crates, as keyword-only arguments:
  - `min_samples_split` and `min_samples_leaf` for decision trees, random
    forests, and boosting
  - `max_features` and `seed` for random forests
  - `max_depth` for `AdaBoostClassifier`
  - `alpha` for `LogisticRegression`
  - `max_iterations` and `tolerance` for the logistic, lasso, and elastic net
    models, `KMeans`, and `GaussianMixture`
  - `init` and `seed` for `KMeans`, and `reg_covar` and `seed` for
    `GaussianMixture`
  - `weights` for the nearest-neighbor models
  - `var_smoothing` for `GaussianNaiveBayes`
- `feature_importances` on fitted decision trees and random forests.
- `predict_proba` and `classes` for `DecisionTreeClassifier` and
  `RandomForestClassifier`.
- Fitted results as attributes:
  - `centroids`, `inertia`, `n_iterations`, and `converged` for `KMeans`
  - `weights`, `means`, `covariances`, `log_likelihood`, `n_iterations`, and
    `converged` for `GaussianMixture`
  - `components`, `mean`, and `explained_variance` for `PCA`
  - `mean` and `scale` for `StandardScaler`
  - `class_priors` for the naive Bayes models, with `means` and `variances` for
    `GaussianNaiveBayes` and `feature_log_prob` for the other two
- `inverse_transform` for `PCA`.
- `average` and `zero_division` for `precision_score`, `recall_score`, and
  `f1_score`, and `zero_division` for `classification_report`.

The defaults are unchanged, so existing code gives the same results.

## 0.2.0 (2026-12-26)

### Added

- `MulticlassLogisticRegression`, for three or more classes.
- `MinMaxScaler`, `VarianceThreshold`, and `SelectKBest`, with the scoring
  functions `f_classif` and `f_regression`.
- `Pipeline`, which chains transformers and an optional estimator.
- Model selection for any estimator with `fit` and `predict`, including your
  own classes: `cross_validate`, `grid_search`, `randomized_search`,
  `learning_curve`, `validation_curve`, and `permutation_importance`.
- The metrics `root_mean_squared_error`, `mean_absolute_error`,
  `binary_log_loss`, `multiclass_log_loss`, `roc_auc_score_ovr`, and
  `classification_report`.

## 0.1.0 (2026-12-25)

First release.
