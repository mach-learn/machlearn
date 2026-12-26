"""Tests that every estimator option reaches the Rust implementation."""

import numpy as np
import pytest

import mach_learn as ml

RNG = np.random.default_rng(0)
RECORDS = RNG.normal(size=(120, 4))
VALUES = 3 * RECORDS[:, 0] + RECORDS[:, 1] ** 2 + RNG.normal(scale=0.5, size=120)
BINARY = (VALUES > np.median(VALUES)).astype(np.int64)
THREE = np.digitize(VALUES, np.quantile(VALUES, [1 / 3, 2 / 3])).astype(np.int64)

TREES = [
    ml.DecisionTreeRegressor,
    ml.DecisionTreeClassifier,
    ml.RandomForestRegressor,
    ml.RandomForestClassifier,
]
BOOSTING = [
    ml.GradientBoostingRegressor,
    ml.GradientBoostingClassifier,
    ml.MulticlassGradientBoostingClassifier,
    ml.AdaBoostClassifier,
]
REGRESSORS = {
    ml.DecisionTreeRegressor,
    ml.RandomForestRegressor,
    ml.GradientBoostingRegressor,
    ml.LassoRegression,
    ml.KNeighborsRegressor,
}


def fit(kind, *args, **options):
    model = kind(*args, **options)
    if kind in REGRESSORS or kind is ml.ElasticNetRegression:
        model.fit(ml.Dataset(RECORDS, VALUES))
    elif kind.__name__.startswith("Multiclass"):
        model.fit(RECORDS, THREE)
    elif kind in (ml.KMeans, ml.GaussianMixture):
        model.fit(RECORDS)
    else:
        model.fit(RECORDS, BINARY)
    return model


def output(model):
    method = getattr(model, "predict_proba", model.predict)
    return method(RECORDS)


@pytest.mark.parametrize("kind", TREES + BOOSTING)
def test_tree_size_limits(kind):
    default = output(fit(kind))
    # No node may be split, so every row gets the same prediction.
    for options in [{"min_samples_split": 1000}, {"min_samples_leaf": 100}]:
        if kind is ml.AdaBoostClassifier:
            # It needs a first tree that is better than guessing.
            with pytest.raises(ValueError, match="random guessing"):
                fit(kind, **options)
            continue
        limited = output(fit(kind, **options))
        assert len(np.unique(limited.round(9), axis=0)) == 1
        assert not np.array_equal(limited, default)
    with pytest.raises(ValueError):
        kind(min_samples_split=1)
    with pytest.raises(ValueError):
        kind(min_samples_leaf=0)


def test_min_samples_leaf_is_respected():
    model = fit(ml.DecisionTreeRegressor, min_samples_leaf=15)
    _, counts = np.unique(model.predict(RECORDS), return_counts=True)
    assert len(counts) > 1
    assert counts.min() >= 15


@pytest.mark.parametrize("kind", [ml.RandomForestRegressor, ml.RandomForestClassifier])
def test_forest_seed_and_max_features(kind):
    def importances(**options):
        return fit(kind, n_estimators=10, **options).feature_importances

    np.testing.assert_array_equal(importances(seed=1), importances(seed=1))
    assert not np.array_equal(importances(seed=1), importances(seed=2))

    # Four features, so these are different names for the same count.
    np.testing.assert_array_equal(
        importances(max_features="sqrt"), importances(max_features=2)
    )
    np.testing.assert_array_equal(
        importances(max_features="log2"), importances(max_features=2)
    )
    np.testing.assert_array_equal(
        importances(max_features=None), importances(max_features=4)
    )
    assert not np.array_equal(importances(max_features=1), importances(max_features=4))
    with pytest.raises(ValueError, match="max_features"):
        kind(max_features="auto")
    with pytest.raises(ValueError, match="at least one"):
        kind(max_features=0)
    with pytest.raises(TypeError):
        kind(max_features=0.5)


@pytest.mark.parametrize("kind", TREES)
def test_feature_importances(kind):
    with pytest.raises(RuntimeError, match="call fit"):
        _ = kind().feature_importances
    importances = fit(kind, max_depth=3).feature_importances
    assert importances.shape == (4,)
    assert importances.sum() == pytest.approx(1.0)
    assert importances.argmax() == 0
    unsplit = fit(kind, max_depth=0).feature_importances
    np.testing.assert_array_equal(unsplit, np.zeros(4))


def test_ada_boost_max_depth():
    stump = output(fit(ml.AdaBoostClassifier, 5))
    np.testing.assert_array_equal(
        output(fit(ml.AdaBoostClassifier, 5, max_depth=1)), stump
    )
    deeper = output(fit(ml.AdaBoostClassifier, 5, max_depth=3))
    assert not np.array_equal(deeper, stump)


@pytest.mark.parametrize(
    "kind, args, loose",
    [
        (ml.LogisticRegression, (), 1e3),
        (ml.MulticlassLogisticRegression, (), 1e3),
        (ml.LassoRegression, (0.1,), 0.5),
        (ml.ElasticNetRegression, (0.1, 0.5), 0.5),
    ],
)
def test_linear_solver_options(kind, args, loose):
    precise = fit(kind, *args, max_iterations=5000, tolerance=1e-9).coefficients
    stopped_early = fit(kind, *args, tolerance=loose).coefficients
    assert not np.allclose(stopped_early, precise, rtol=1e-6)
    # Too few iterations is an error rather than a poor fit.
    with pytest.raises(ValueError, match="converge"):
        fit(kind, *args, max_iterations=1, tolerance=1e-12)
    with pytest.raises(ValueError):
        kind(*args, max_iterations=0)
    with pytest.raises(ValueError):
        kind(*args, tolerance=-1.0)


def test_logistic_regression_alpha():
    weak = fit(ml.LogisticRegression, alpha=0.01).coefficients
    strong = fit(ml.LogisticRegression, alpha=100.0).coefficients
    assert np.linalg.norm(strong) < np.linalg.norm(weak)
    with pytest.raises(ValueError):
        ml.LogisticRegression(alpha=-1.0)


def test_kmeans_options():
    def labels(**options):
        return fit(ml.KMeans, 5, **options).predict(RECORDS)

    np.testing.assert_array_equal(labels(seed=1), labels(seed=1))
    assert not np.array_equal(labels(seed=1), labels(seed=2))
    assert not np.array_equal(labels(init="random"), labels(init="k-means++"))
    assert not np.array_equal(labels(max_iterations=1), labels())
    assert not np.array_equal(labels(tolerance=1e6), labels())
    with pytest.raises(ValueError, match="init"):
        ml.KMeans(2, init="best")
    with pytest.raises(ValueError):
        ml.KMeans(2, max_iterations=0)


def test_gaussian_mixture_options():
    def probabilities(**options):
        return output(fit(ml.GaussianMixture, 3, **options))

    default = probabilities()
    np.testing.assert_array_equal(probabilities(seed=42), default)
    for options in [
        {"seed": 1},
        {"max_iterations": 1},
        {"tolerance": 10.0},
        {"reg_covar": 1.0},
    ]:
        assert not np.allclose(probabilities(**options), default), options
    with pytest.raises(ValueError):
        ml.GaussianMixture(3, reg_covar=-1.0)


def test_neighbor_weights():
    records = np.array([[0.0], [3.0]])
    query = np.array([[1.0]])
    predictions = {}
    for weights in ["uniform", "distance"]:
        model = ml.KNeighborsRegressor(2, weights=weights)
        model.fit(ml.Dataset(records, np.array([0.0, 30.0])))
        predictions[weights] = model.predict(query)[0]
    # Distances are 1 and 2, so the weights are 1 and 1/2.
    assert predictions["uniform"] == pytest.approx(15.0)
    assert predictions["distance"] == pytest.approx(10.0)

    # Two distant neighbors outvote a near one only when weights are uniform.
    records = np.array([[0.0], [5.0], [5.1]])
    labels = np.array([0, 1, 1], dtype=np.int64)
    for weights, expected in [("uniform", 1), ("distance", 0)]:
        classifier = ml.KNeighborsClassifier(3, weights=weights)
        classifier.fit(records, labels)
        assert classifier.predict(query)[0] == expected
    for kind in [ml.KNeighborsRegressor, ml.KNeighborsClassifier]:
        with pytest.raises(ValueError, match="weights"):
            kind(2, weights="nearest")


def test_gaussian_naive_bayes_var_smoothing():
    default = output(fit(ml.GaussianNaiveBayes))
    smoothed = output(fit(ml.GaussianNaiveBayes, var_smoothing=10.0))
    assert np.abs(smoothed - 0.5).max() < np.abs(default - 0.5).max()
    with pytest.raises(ValueError):
        ml.GaussianNaiveBayes(var_smoothing=-1.0)


ACTUAL = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
PREDICTED = np.array([0, 0, 1, 1, 0, 0], dtype=np.int64)


@pytest.mark.parametrize("weights", [None, np.array([1.0, 2.0, 1.0, 3.0, 1.0, 2.0])])
@pytest.mark.parametrize("name", ["precision", "recall", "f1"])
def test_metric_averaging_and_zero_division(name, weights):
    score = getattr(ml, f"{name}_score")

    def averaged(**options):
        return score(ACTUAL, PREDICTED, sample_weight=weights, **options)

    report = ml.classification_report(ACTUAL, PREDICTED, sample_weight=weights)
    per_class = getattr(report, name)
    assert averaged() == averaged(average="macro")
    assert averaged(average="macro") == pytest.approx(per_class.mean())
    assert averaged(average="weighted") == pytest.approx(
        np.average(per_class, weights=report.support)
    )
    assert averaged(average="micro") == pytest.approx(report.accuracy)
    for options in [{"average": "binary"}, {"zero_division": 2}]:
        with pytest.raises(ValueError, match=next(iter(options))):
            averaged(**options)


def test_zero_division():
    # Class 2 is never predicted, so its precision is undefined.
    zero = ml.precision_score(ACTUAL, PREDICTED, zero_division=0)
    one = ml.precision_score(ACTUAL, PREDICTED, zero_division=1)
    assert one - zero == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        ml.precision_score(ACTUAL, PREDICTED, zero_division="error")
    for weights in [None, np.ones(6)]:
        report = ml.classification_report(
            ACTUAL, PREDICTED, sample_weight=weights, zero_division=1
        )
        assert report.precision[2] == 1.0
        with pytest.raises(ValueError):
            ml.classification_report(
                ACTUAL, PREDICTED, sample_weight=weights, zero_division="error"
            )


def test_new_options_are_keyword_only():
    with pytest.raises(TypeError):
        ml.RandomForestRegressor(10, None, 2)
    with pytest.raises(TypeError):
        ml.precision_score(ACTUAL, PREDICTED, None, "micro")
