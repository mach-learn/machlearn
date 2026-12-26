"""Tests that fitted results reach Python with the right values."""

import numpy as np
import pytest

import mach_learn as ml

RNG = np.random.default_rng(1)
RECORDS = np.vstack([RNG.normal(center, 1.0, size=(40, 3)) for center in (0, 4, 9)])
# Unordered, non-contiguous labels, so column order is really checked.
LABELS = np.repeat([7, -2, 3], 40).astype(np.int64)
CLASSES = [-2, 3, 7]
COUNTS = RNG.poisson(3.0, size=(120, 4)).astype(np.float64)

ATTRIBUTES = [
    (lambda: ml.DecisionTreeClassifier(), ["classes"]),
    (lambda: ml.RandomForestClassifier(), ["classes"]),
    (lambda: ml.KMeans(3), ["centroids", "inertia", "n_iterations", "converged"]),
    (
        lambda: ml.GaussianMixture(3),
        ["weights", "means", "covariances", "log_likelihood", "n_iterations", "converged"],
    ),
    (lambda: ml.PCA(), ["components", "mean", "explained_variance"]),
    (lambda: ml.StandardScaler(), ["mean", "scale"]),
    (lambda: ml.GaussianNaiveBayes(), ["class_priors", "means", "variances"]),
    (lambda: ml.MultinomialNaiveBayes(), ["class_priors", "feature_log_prob"]),
    (lambda: ml.BernoulliNaiveBayes(), ["class_priors", "feature_log_prob"]),
]


@pytest.mark.parametrize(
    ("make", "name"), [(make, name) for make, names in ATTRIBUTES for name in names]
)
def test_attributes_need_fit(make, name):
    with pytest.raises(RuntimeError, match=rf"call fit\(\) before reading {name}"):
        getattr(make(), name)


def test_methods_need_fit():
    for model in (ml.DecisionTreeClassifier(), ml.RandomForestClassifier()):
        with pytest.raises(RuntimeError, match="before predict_proba"):
            model.predict_proba(RECORDS)
    with pytest.raises(RuntimeError, match="before inverse_transform"):
        ml.PCA().inverse_transform(RECORDS)


def test_tree_probabilities_are_leaf_shares():
    records = np.array([[0.0], [0.0], [0.0], [0.0], [1.0]])
    targets = np.array([5, 5, 5, 2, 2], dtype=np.int64)
    model = ml.DecisionTreeClassifier()
    model.fit(records, targets)
    assert model.classes.tolist() == [2, 5]
    np.testing.assert_allclose(
        model.predict_proba(np.array([[0.0], [1.0]])), [[0.25, 0.75], [1.0, 0.0]]
    )
    model.fit(records, targets, sample_weight=np.array([1.0, 1.0, 1.0, 3.0, 1.0]))
    np.testing.assert_allclose(model.predict_proba(np.array([[0.0]])), [[0.5, 0.5]])


@pytest.mark.parametrize("kind", [ml.DecisionTreeClassifier, ml.RandomForestClassifier])
def test_tree_probabilities_match_predictions(kind):
    model = kind(max_depth=1)
    model.fit(RECORDS, LABELS)
    probabilities = model.predict_proba(RECORDS)
    assert model.classes.dtype == np.int64
    assert model.classes.tolist() == CLASSES
    assert probabilities.shape == (120, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(
        model.classes[probabilities.argmax(axis=1)], model.predict(RECORDS)
    )
    # The probabilities work with the metrics that need them.
    assert ml.multiclass_log_loss(LABELS, probabilities, model.classes) > 0


def test_kmeans():
    model = ml.KMeans(3)
    model.fit(RECORDS)
    labels = model.predict(RECORDS)
    expected = [RECORDS[labels == cluster].mean(axis=0) for cluster in range(3)]
    np.testing.assert_allclose(model.centroids, expected)
    distances = ((RECORDS - model.centroids[labels]) ** 2).sum()
    assert model.inertia == pytest.approx(distances)
    assert model.converged is True
    assert 1 <= model.n_iterations <= 300

    limited = ml.KMeans(3, init="random", max_iterations=1, tolerance=1e-12)
    limited.fit(RECORDS)
    assert limited.n_iterations == 1
    assert limited.converged is False


def test_gaussian_mixture():
    model = ml.GaussianMixture(3)
    model.fit(RECORDS)
    assert model.weights.shape == (3,)
    assert model.means.shape == (3, 3)
    assert model.covariances.shape == (3, 3, 3)
    assert model.weights.sum() == pytest.approx(1.0)
    assert model.converged is True
    assert 1 <= model.n_iterations <= 100

    # The parameters must reproduce the model's own probabilities.
    joint = np.empty((120, 3))
    for index in range(3):
        offset = RECORDS - model.means[index]
        covariance = model.covariances[index]
        distance = np.einsum("ij,ij->i", offset @ np.linalg.inv(covariance), offset)
        log_norm = 3 * np.log(2 * np.pi) + np.linalg.slogdet(covariance)[1]
        joint[:, index] = model.weights[index] * np.exp(-0.5 * (distance + log_norm))
    total = joint.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(model.predict_proba(RECORDS), joint / total, atol=1e-9)
    assert model.log_likelihood == pytest.approx(np.log(total).mean(), abs=1e-2)


def test_pca():
    model = ml.PCA()
    projected = model.fit_transform(RECORDS)
    np.testing.assert_allclose(model.mean, RECORDS.mean(axis=0))
    np.testing.assert_allclose(model.components @ model.components.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(projected, (RECORDS - model.mean) @ model.components.T)
    np.testing.assert_allclose(model.explained_variance, projected.var(axis=0, ddof=1))
    np.testing.assert_allclose(
        model.explained_variance_ratio,
        model.explained_variance / model.explained_variance.sum(),
    )
    np.testing.assert_allclose(model.inverse_transform(projected), RECORDS)

    reduced = ml.PCA(1)
    projected = reduced.fit_transform(RECORDS)
    assert reduced.components.shape == (1, 3)
    np.testing.assert_allclose(
        reduced.inverse_transform(projected), projected @ reduced.components + reduced.mean
    )
    with pytest.raises(ValueError):
        reduced.inverse_transform(RECORDS)


def test_standard_scaler():
    scaler = ml.StandardScaler()
    scaled = scaler.fit_transform(RECORDS)
    np.testing.assert_allclose(scaler.mean, RECORDS.mean(axis=0))
    np.testing.assert_allclose(scaler.scale, RECORDS.std(axis=0))
    np.testing.assert_allclose(scaled * scaler.scale + scaler.mean, RECORDS)


def test_attributes_are_copies():
    scaler = ml.StandardScaler()
    scaler.fit(RECORDS)
    scaler.mean[:] = 100.0
    np.testing.assert_allclose(scaler.mean, RECORDS.mean(axis=0))


def test_gaussian_naive_bayes():
    model = ml.GaussianNaiveBayes(var_smoothing=0.1)
    keep = slice(20, None)  # Unequal class sizes: 20, 40, 40.
    records, labels = RECORDS[keep], LABELS[keep]
    model.fit(records, labels)
    groups = [records[labels == label] for label in CLASSES]
    np.testing.assert_allclose(model.class_priors, [0.4, 0.4, 0.2])
    np.testing.assert_allclose(model.means, [group.mean(axis=0) for group in groups])
    smoothing = 0.1 * records.var(axis=0).max()
    np.testing.assert_allclose(
        model.variances, [group.var(axis=0) + smoothing for group in groups]
    )


def test_multinomial_naive_bayes():
    model = ml.MultinomialNaiveBayes(alpha=0.5)
    model.fit(COUNTS, LABELS)
    np.testing.assert_allclose(model.class_priors, [1 / 3] * 3)
    totals = np.array([COUNTS[LABELS == label].sum(axis=0) + 0.5 for label in CLASSES])
    np.testing.assert_allclose(
        model.feature_log_prob, np.log(totals / totals.sum(axis=1, keepdims=True))
    )


def test_bernoulli_naive_bayes():
    model = ml.BernoulliNaiveBayes(alpha=0.5, binarize=2.0)
    model.fit(COUNTS, LABELS)
    np.testing.assert_allclose(model.class_priors, [1 / 3] * 3)
    present = np.array([(COUNTS[LABELS == label] > 2.0).sum(axis=0) for label in CLASSES])
    np.testing.assert_allclose(model.feature_log_prob, np.log((present + 0.5) / (40 + 1.0)))
