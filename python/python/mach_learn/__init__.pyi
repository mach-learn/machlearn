from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal, Protocol, overload

import numpy as np
from numpy.typing import NDArray

class Dataset:
    def __init__(self, records: NDArray[np.float64], targets: NDArray[np.float64]) -> None: ...
    @property
    def shape(self) -> tuple[int, int]: ...
    @property
    def records(self) -> NDArray[np.float64]: ...
    @property
    def targets(self) -> NDArray[np.float64]: ...

class LinearRegression:
    def __init__(self, fit_intercept: bool = True) -> None: ...
    def fit(
        self, dataset: Dataset, sample_weight: NDArray[np.float64] | None = None
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...

class LogisticRegression:
    def __init__(
        self,
        fit_intercept: bool = True,
        class_weight: Literal["balanced"] | None = None,
        *,
        alpha: float = 1.0,
        max_iterations: int = 100,
        tolerance: float = 1e-10,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> tuple[int, int]: ...
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...

class KMeans:
    def __init__(
        self,
        n_clusters: int,
        *,
        init: Literal["k-means++", "random"] = "k-means++",
        max_iterations: int = 300,
        tolerance: float = 1e-4,
        seed: int = 42,
    ) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    @property
    def centroids(self) -> NDArray[np.float64]: ...
    @property
    def inertia(self) -> float: ...
    @property
    def n_iterations(self) -> int: ...
    @property
    def converged(self) -> bool: ...

class DBSCAN:
    def __init__(self, eps: float, min_samples: int) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def labels(self) -> NDArray[np.int64]: ...
    def n_clusters(self) -> int: ...

class GaussianMixture:
    def __init__(
        self,
        n_components: int,
        *,
        max_iterations: int = 100,
        tolerance: float = 1e-3,
        reg_covar: float = 1e-6,
        seed: int = 42,
    ) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def weights(self) -> NDArray[np.float64]: ...
    @property
    def means(self) -> NDArray[np.float64]: ...
    @property
    def covariances(self) -> NDArray[np.float64]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def n_iterations(self) -> int: ...
    @property
    def converged(self) -> bool: ...

class PCA:
    def __init__(self, n_components: int | None = None) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def explained_variance_ratio(self) -> NDArray[np.float64]: ...
    @property
    def components(self) -> NDArray[np.float64]: ...
    @property
    def mean(self) -> NDArray[np.float64]: ...
    @property
    def explained_variance(self) -> NDArray[np.float64]: ...
    def inverse_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...

class StandardScaler:
    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def mean(self) -> NDArray[np.float64]: ...
    @property
    def scale(self) -> NDArray[np.float64]: ...

class DecisionTreeRegressor:
    def __init__(
        self,
        max_depth: int | None = None,
        *,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None: ...
    def fit(
        self, dataset: Dataset, sample_weight: NDArray[np.float64] | None = None
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def feature_importances(self) -> NDArray[np.float64]: ...

class DecisionTreeClassifier:
    def __init__(
        self,
        max_depth: int | None = None,
        class_weight: Literal["balanced"] | None = None,
        *,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    @property
    def feature_importances(self) -> NDArray[np.float64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...

class RandomForestRegressor:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        *,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Literal["sqrt", "log2"] | int | None = None,
        seed: int = 42,
    ) -> None: ...
    def fit(
        self, dataset: Dataset, sample_weight: NDArray[np.float64] | None = None
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def feature_importances(self) -> NDArray[np.float64]: ...

class RandomForestClassifier:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        class_weight: Literal["balanced"] | None = None,
        *,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Literal["sqrt", "log2"] | int | None = "sqrt",
        seed: int = 42,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    @property
    def feature_importances(self) -> NDArray[np.float64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...

class GradientBoostingRegressor:
    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int | None = 3,
        *,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None: ...
    def fit(
        self, dataset: Dataset, sample_weight: NDArray[np.float64] | None = None
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...

class GradientBoostingClassifier:
    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int | None = 3,
        class_weight: Literal["balanced"] | None = None,
        *,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> tuple[int, int]: ...

class MulticlassGradientBoostingClassifier:
    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int | None = 3,
        class_weight: Literal["balanced"] | None = None,
        *,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...

class HistGradientBoostingRegressor:
    def __init__(
        self,
        max_iterations: int = 100,
        learning_rate: float = 0.1,
        max_leaf_nodes: int = 31,
        *,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        max_bins: int = 255,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        patience: int = 10,
        tolerance: float = 1e-7,
        seed: int = 0,
    ) -> None: ...
    def fit(
        self,
        data: Dataset | NDArray[np.float64],
        targets: NDArray[np.float64] | None = None,
        *,
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def n_iterations(self) -> int: ...
    @property
    def training_losses(self) -> NDArray[np.float64]: ...
    @property
    def validation_losses(self) -> NDArray[np.float64]: ...

class HistGradientBoostingClassifier:
    def __init__(
        self,
        max_iterations: int = 100,
        learning_rate: float = 0.1,
        max_leaf_nodes: int = 31,
        class_weight: Literal["balanced"] | None = None,
        *,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        max_bins: int = 255,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        patience: int = 10,
        tolerance: float = 1e-7,
        seed: int = 0,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...
    @property
    def n_iterations(self) -> int: ...
    @property
    def training_losses(self) -> NDArray[np.float64]: ...
    @property
    def validation_losses(self) -> NDArray[np.float64]: ...

class AdaBoostClassifier:
    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        class_weight: Literal["balanced"] | None = None,
        *,
        max_depth: int | None = 1,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> tuple[int, int]: ...

class KNeighborsRegressor:
    def __init__(
        self,
        n_neighbors: int,
        *,
        weights: Literal["uniform", "distance"] = "uniform",
    ) -> None: ...
    def fit(self, dataset: Dataset) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...

class KNeighborsClassifier:
    def __init__(
        self,
        n_neighbors: int,
        *,
        weights: Literal["uniform", "distance"] = "uniform",
    ) -> None: ...
    def fit(self, records: NDArray[np.float64], targets: NDArray[np.int64]) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...

class MulticlassLogisticRegression:
    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        class_weight: Literal["balanced"] | None = None,
        *,
        max_iterations: int = 100,
        tolerance: float = 1e-10,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def intercepts(self) -> NDArray[np.float64]: ...

class SupportVectorClassifier:
    def __init__(
        self,
        c: float = 1.0,
        kernel: Literal["linear", "rbf", "poly", "sigmoid"] = "rbf",
        gamma: Literal["scale", "auto"] | float = "scale",
        class_weight: Literal["balanced"] | None = None,
        *,
        degree: int = 3,
        coef0: float = 0.0,
        tolerance: float = 1e-3,
        max_iterations: int = 10_000_000,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def decision_function(
        self, records: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...
    @property
    def support_indices(self) -> NDArray[np.uintp]: ...
    @property
    def support_vectors(self) -> NDArray[np.float64]: ...

class SupportVectorRegressor:
    def __init__(
        self,
        c: float = 1.0,
        kernel: Literal["linear", "rbf", "poly", "sigmoid"] = "rbf",
        gamma: Literal["scale", "auto"] | float = "scale",
        epsilon: float = 0.1,
        *,
        degree: int = 3,
        coef0: float = 0.0,
        tolerance: float = 1e-3,
        max_iterations: int = 10_000_000,
    ) -> None: ...
    def fit(
        self, dataset: Dataset, sample_weight: NDArray[np.float64] | None = None
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def support_indices(self) -> NDArray[np.uintp]: ...
    @property
    def support_vectors(self) -> NDArray[np.float64]: ...

class RidgeRegression:
    def __init__(self, alpha: float, fit_intercept: bool = True) -> None: ...
    def fit(
        self, dataset: Dataset, sample_weight: NDArray[np.float64] | None = None
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...

class LassoRegression:
    def __init__(
        self,
        alpha: float,
        fit_intercept: bool = True,
        *,
        max_iterations: int = 1000,
        tolerance: float = 1e-4,
    ) -> None: ...
    def fit(
        self, dataset: Dataset, sample_weight: NDArray[np.float64] | None = None
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...

class ElasticNetRegression:
    def __init__(
        self,
        alpha: float,
        l1_ratio: float,
        fit_intercept: bool = True,
        *,
        max_iterations: int = 1000,
        tolerance: float = 1e-4,
    ) -> None: ...
    def fit(
        self, dataset: Dataset, sample_weight: NDArray[np.float64] | None = None
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...

class LinearDiscriminantAnalysis:
    def __init__(self) -> None: ...
    def fit(self, records: NDArray[np.float64], targets: NDArray[np.int64]) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...

class GaussianNaiveBayes:
    def __init__(
        self,
        *,
        var_smoothing: float = 1e-9,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...
    @property
    def class_priors(self) -> NDArray[np.float64]: ...
    @property
    def means(self) -> NDArray[np.float64]: ...
    @property
    def variances(self) -> NDArray[np.float64]: ...

class MultinomialNaiveBayes:
    def __init__(self, alpha: float = 1.0, fit_prior: bool = True) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...
    @property
    def class_priors(self) -> NDArray[np.float64]: ...
    @property
    def feature_log_prob(self) -> NDArray[np.float64]: ...

class BernoulliNaiveBayes:
    def __init__(
        self,
        alpha: float = 1.0,
        fit_prior: bool = True,
        binarize: float | None = 0.0,
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64],
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...
    @property
    def class_priors(self) -> NDArray[np.float64]: ...
    @property
    def feature_log_prob(self) -> NDArray[np.float64]: ...

class MinMaxScaler:
    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def inverse_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def data_min(self) -> NDArray[np.float64]: ...
    @property
    def data_max(self) -> NDArray[np.float64]: ...

class VarianceThreshold:
    def __init__(self, threshold: float = 0.0) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def variances(self) -> NDArray[np.float64]: ...
    @property
    def selected_indices(self) -> NDArray[np.int64]: ...

class SelectKBest:
    def __init__(
        self, k: int, score_func: Literal["f_classif", "f_regression"] = "f_classif"
    ) -> None: ...
    def fit(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64] | NDArray[np.float64],
    ) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(
        self,
        records: NDArray[np.float64],
        targets: NDArray[np.int64] | NDArray[np.float64],
    ) -> NDArray[np.float64]: ...
    @property
    def scores(self) -> NDArray[np.float64]: ...
    @property
    def selected_indices(self) -> NDArray[np.int64]: ...

def f_classif(
    records: NDArray[np.float64], targets: NDArray[np.int64]
) -> NDArray[np.float64]: ...
def f_regression(
    records: NDArray[np.float64], targets: NDArray[np.float64]
) -> NDArray[np.float64]: ...

class _Transformer(Protocol):
    def fit_transform(
        self, records: NDArray[np.float64], /
    ) -> NDArray[np.float64]: ...
    def transform(self, records: NDArray[np.float64], /) -> NDArray[np.float64]: ...

class _Predictor(Protocol):
    def predict(self, records: NDArray[np.float64], /) -> NDArray[Any]: ...

class ColumnTransformer:
    def __init__(
        self,
        transformers: Sequence[tuple[Sequence[int], _Transformer]],
        remainder: Literal["drop", "passthrough"] = "drop",
    ) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def transformers(self) -> list[tuple[list[int], _Transformer]]: ...
    @property
    def remainder(self) -> Literal["drop", "passthrough"]: ...

class Pipeline:
    def __init__(
        self, steps: Sequence[_Transformer], estimator: _Predictor | None = None
    ) -> None: ...
    def fit(
        self,
        data: Dataset | NDArray[np.float64],
        targets: NDArray[np.int64] | NDArray[np.float64] | None = None,
        sample_weight: NDArray[np.float64] | None = None,
    ) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def predict(self, records: NDArray[np.float64]) -> NDArray[Any]: ...
    def predict_proba(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> NDArray[np.int64]: ...
    @property
    def steps(self) -> list[Any]: ...
    @property
    def estimator(self) -> Any | None: ...

class SimpleImputer:
    @staticmethod
    def mean() -> SimpleImputer: ...
    @staticmethod
    def median() -> SimpleImputer: ...
    @staticmethod
    def constant(value: float) -> SimpleImputer: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def fill_values(self) -> NDArray[np.float64]: ...

class PolynomialFeatures:
    def __init__(
        self,
        degree: int,
        include_bias: bool = True,
        interaction_only: bool = False,
    ) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...

class LabelEncoder:
    def __init__(self) -> None: ...
    def fit(self, labels: list[str]) -> None: ...
    def transform(self, labels: list[str]) -> NDArray[np.int64]: ...
    def inverse_transform(self, codes: list[int]) -> list[str]: ...
    @property
    def classes(self) -> list[str]: ...

class OneHotEncoder:
    def __init__(self, drop_first: bool = False) -> None: ...
    def fit(self, labels: list[str]) -> None: ...
    def transform(self, labels: list[str]) -> NDArray[np.float64]: ...
    @property
    def classes(self) -> list[str]: ...

class ColumnOneHotEncoder:
    def __init__(
        self,
        drop_first: bool = False,
        handle_unknown: Literal["error", "ignore"] = "error",
    ) -> None: ...
    def fit(self, records: NDArray[np.float64]) -> None: ...
    def transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def fit_transform(self, records: NDArray[np.float64]) -> NDArray[np.float64]: ...
    @property
    def categories(self) -> list[NDArray[np.float64]]: ...

def train_test_split(
    dataset: Dataset,
    test_fraction: float,
    seed: int = 42,
    shuffle: bool = True,
) -> tuple[Dataset, Dataset]: ...

class KFold:
    def __init__(self, n_splits: int, shuffle: bool = False, seed: int = 42) -> None: ...
    def split(
        self, n_samples: int
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]: ...

class StratifiedKFold:
    def __init__(self, n_splits: int, shuffle: bool = False, seed: int = 42) -> None: ...
    def split(
        self, targets: list[int]
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]: ...

_Groups = NDArray[np.int64] | NDArray[np.str_] | Sequence[int] | Sequence[str]

class GroupKFold:
    def __init__(self, n_splits: int) -> None: ...
    def split(
        self, groups: _Groups
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]: ...

class TimeSeriesSplit:
    def __init__(
        self,
        n_splits: int,
        *,
        max_train_size: int | None = None,
        test_size: int | None = None,
        gap: int = 0,
    ) -> None: ...
    def split(
        self, n_samples: int
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]: ...

_Splitter = KFold | StratifiedKFold | GroupKFold | TimeSeriesSplit

def accuracy_score(
    actual: NDArray[np.int64],
    predicted: NDArray[np.int64],
    sample_weight: NDArray[np.float64] | None = None,
) -> float: ...
def mean_squared_error(
    actual: NDArray[np.float64],
    predicted: NDArray[np.float64],
    sample_weight: NDArray[np.float64] | None = None,
) -> float: ...
def r2_score(
    actual: NDArray[np.float64],
    predicted: NDArray[np.float64],
    sample_weight: NDArray[np.float64] | None = None,
) -> float: ...
def precision_score(
    actual: NDArray[np.int64],
    predicted: NDArray[np.int64],
    sample_weight: NDArray[np.float64] | None = None,
    *,
    average: Literal["macro", "weighted", "micro"] = "macro",
    zero_division: Literal[0, 1, "error"] = 0,
) -> float: ...
def recall_score(
    actual: NDArray[np.int64],
    predicted: NDArray[np.int64],
    sample_weight: NDArray[np.float64] | None = None,
    *,
    average: Literal["macro", "weighted", "micro"] = "macro",
    zero_division: Literal[0, 1, "error"] = 0,
) -> float: ...
def f1_score(
    actual: NDArray[np.int64],
    predicted: NDArray[np.int64],
    sample_weight: NDArray[np.float64] | None = None,
    *,
    average: Literal["macro", "weighted", "micro"] = "macro",
    zero_division: Literal[0, 1, "error"] = 0,
) -> float: ...
def roc_auc_score(
    actual: NDArray[np.int64],
    positive_probabilities: NDArray[np.float64],
    positive_label: int,
    sample_weight: NDArray[np.float64] | None = None,
) -> float: ...
@overload
def confusion_matrix(
    actual: NDArray[np.int64],
    predicted: NDArray[np.int64],
    sample_weight: None = None,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]: ...
@overload
def confusion_matrix(
    actual: NDArray[np.int64],
    predicted: NDArray[np.int64],
    sample_weight: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
def root_mean_squared_error(
    actual: NDArray[np.float64],
    predicted: NDArray[np.float64],
    sample_weight: NDArray[np.float64] | None = None,
) -> float: ...
def mean_absolute_error(
    actual: NDArray[np.float64],
    predicted: NDArray[np.float64],
    sample_weight: NDArray[np.float64] | None = None,
) -> float: ...
def binary_log_loss(
    actual: NDArray[np.int64],
    positive_probabilities: NDArray[np.float64],
    positive_label: int,
    sample_weight: NDArray[np.float64] | None = None,
) -> float: ...
def multiclass_log_loss(
    actual: NDArray[np.int64],
    probabilities: NDArray[np.float64],
    classes: NDArray[np.int64],
    sample_weight: NDArray[np.float64] | None = None,
) -> float: ...
def roc_auc_score_ovr(
    actual: NDArray[np.int64],
    probabilities: NDArray[np.float64],
    classes: NDArray[np.int64],
    sample_weight: NDArray[np.float64] | None = None,
) -> float: ...

class ClassificationReport:
    @property
    def classes(self) -> NDArray[np.int64]: ...
    @property
    def precision(self) -> NDArray[np.float64]: ...
    @property
    def recall(self) -> NDArray[np.float64]: ...
    @property
    def f1(self) -> NDArray[np.float64]: ...
    @property
    def support(self) -> NDArray[np.int64] | NDArray[np.float64]: ...
    @property
    def accuracy(self) -> float: ...

def classification_report(
    actual: NDArray[np.int64],
    predicted: NDArray[np.int64],
    sample_weight: NDArray[np.float64] | None = None,
    *,
    zero_division: Literal[0, 1, "error"] = 0,
) -> ClassificationReport: ...

class GridSearchEntry:
    @property
    def params(self) -> dict[str, Any]: ...
    @property
    def scores(self) -> NDArray[np.float64]: ...
    @property
    def mean_score(self) -> float: ...
    @property
    def rank(self) -> int: ...

class GridSearchResult:
    @property
    def entries(self) -> list[GridSearchEntry]: ...
    @property
    def best(self) -> GridSearchEntry | None: ...
    def __len__(self) -> int: ...

class PermutationImportance:
    @property
    def importances(self) -> NDArray[np.float64]: ...
    @property
    def importances_mean(self) -> NDArray[np.float64]: ...
    @property
    def importances_std(self) -> NDArray[np.float64]: ...

def cross_validate(
    estimator_factory: Callable[[], Any],
    records: NDArray[np.float64],
    targets: NDArray[np.int64] | NDArray[np.float64],
    cv: _Splitter,
    scorer: Callable[..., float],
    sample_weight: NDArray[np.float64] | None = None,
    *,
    probabilities: bool = False,
    groups: _Groups | None = None,
) -> NDArray[np.float64]: ...
def grid_search(
    estimator_factory: Callable[..., Any],
    param_grid: dict[str, Any],
    records: NDArray[np.float64],
    targets: NDArray[np.int64] | NDArray[np.float64],
    cv: _Splitter,
    scorer: Callable[..., float],
    *,
    maximize: bool,
    sample_weight: NDArray[np.float64] | None = None,
    probabilities: bool = False,
    groups: _Groups | None = None,
) -> GridSearchResult: ...
def randomized_search(
    estimator_factory: Callable[..., Any],
    param_grid: dict[str, Any],
    records: NDArray[np.float64],
    targets: NDArray[np.int64] | NDArray[np.float64],
    cv: _Splitter,
    scorer: Callable[..., float],
    *,
    n_iter: int,
    maximize: bool,
    seed: int = 42,
    sample_weight: NDArray[np.float64] | None = None,
    probabilities: bool = False,
    groups: _Groups | None = None,
) -> GridSearchResult: ...
def learning_curve(
    estimator_factory: Callable[[], Any],
    train_sizes: Sequence[int],
    records: NDArray[np.float64],
    targets: NDArray[np.int64] | NDArray[np.float64],
    cv: _Splitter,
    scorer: Callable[..., float],
    *,
    probabilities: bool = False,
    groups: _Groups | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def validation_curve(
    estimator_factory: Callable[..., Any],
    param_name: str,
    param_range: Iterable[Any],
    records: NDArray[np.float64],
    targets: NDArray[np.int64] | NDArray[np.float64],
    cv: _Splitter,
    scorer: Callable[..., float],
    *,
    probabilities: bool = False,
    groups: _Groups | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def permutation_importance(
    model: _Predictor,
    records: NDArray[np.float64],
    targets: NDArray[np.int64] | NDArray[np.float64],
    scorer: Callable[..., float],
    *,
    maximize: bool,
    n_repeats: int = 5,
    seed: int = 42,
    probabilities: bool = False,
) -> PermutationImportance: ...
