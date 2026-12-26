"""End-to-end tests for the mach_learn PyO3 bindings.

These exercise the compiled extension (install it first with
``maturin develop`` from the ``python/`` directory), covering every bound
class/function so the bindings don't silently rot as the Rust API evolves.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

import mach_learn

REG_RECORDS = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
REG_TARGETS = np.array([9.0, 8.0, 19.0, 18.0])  # = 2 * col0 + 3 * col1 + 1

CLF_RECORDS = np.array(
    [[0.1, 1.0], [0.2, 1.1], [5.0, 6.0], [5.2, 6.3], [0.15, 0.9], [5.1, 6.1]]
)
CLF_TARGETS = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)


def test_dataset_and_train_test_split():
    dataset = mach_learn.Dataset(REG_RECORDS, REG_TARGETS)
    assert dataset.shape == (4, 2)
    np.testing.assert_allclose(dataset.records, REG_RECORDS)
    np.testing.assert_allclose(dataset.targets, REG_TARGETS)

    train, test = mach_learn.train_test_split(dataset, 0.25, seed=7, shuffle=True)
    assert train.shape[0] + test.shape[0] == 4


def test_linear_regression():
    dataset = mach_learn.Dataset(REG_RECORDS, REG_TARGETS)
    model = mach_learn.LinearRegression()
    model.fit(dataset)
    predictions = model.predict(REG_RECORDS)
    assert mach_learn.r2_score(REG_TARGETS, predictions) > 0.99

    with pytest.raises(RuntimeError):
        mach_learn.LinearRegression().predict(REG_RECORDS)


@pytest.mark.parametrize(
    "make_model",
    [
        lambda: mach_learn.RidgeRegression(alpha=0.5),
        lambda: mach_learn.LassoRegression(alpha=0.1),
        lambda: mach_learn.ElasticNetRegression(alpha=0.1, l1_ratio=0.5),
        lambda: mach_learn.DecisionTreeRegressor(),
        lambda: mach_learn.RandomForestRegressor(n_estimators=10),
        lambda: mach_learn.KNeighborsRegressor(3),
        lambda: mach_learn.GradientBoostingRegressor(n_estimators=20, max_depth=2),
    ],
)
def test_dataset_based_regressors_fit_predict(make_model):
    dataset = mach_learn.Dataset(REG_RECORDS, REG_TARGETS)
    model = make_model()
    model.fit(dataset)
    predictions = model.predict(REG_RECORDS)
    assert predictions.shape == (4,)
    assert np.all(np.isfinite(predictions))


@pytest.mark.parametrize(
    "make_model",
    [
        lambda: mach_learn.LogisticRegression(),
        lambda: mach_learn.DecisionTreeClassifier(max_depth=3),
        lambda: mach_learn.RandomForestClassifier(n_estimators=10, max_depth=3),
        lambda: mach_learn.KNeighborsClassifier(3),
        lambda: mach_learn.GaussianNaiveBayes(),
        lambda: mach_learn.MultinomialNaiveBayes(),
        lambda: mach_learn.LinearDiscriminantAnalysis(),
        lambda: mach_learn.GradientBoostingClassifier(n_estimators=20, max_depth=2),
        lambda: mach_learn.AdaBoostClassifier(n_estimators=10),
    ],
)
def test_raw_array_classifiers_fit_predict(make_model):
    model = make_model()
    model.fit(CLF_RECORDS, CLF_TARGETS)
    predictions = model.predict(CLF_RECORDS)
    assert mach_learn.accuracy_score(CLF_TARGETS, predictions) == 1.0


def test_multiclass_gradient_boosting_classifier():
    records = np.array([[0.0], [0.5], [1.0], [5.0], [5.5], [6.0], [10.0], [10.5], [11.0]])
    targets = np.array([3, 3, 3, 7, 7, 7, 9, 9, 9], dtype=np.int64)
    model = mach_learn.MulticlassGradientBoostingClassifier(n_estimators=20, max_depth=2)
    with pytest.raises(RuntimeError):
        model.predict(records)
    model.fit(records, targets)
    np.testing.assert_array_equal(model.classes, [3, 7, 9])
    np.testing.assert_array_equal(model.predict(records), targets)
    proba = model.predict_proba(records)
    assert proba.shape == (9, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_bernoulli_naive_bayes():
    # Bernoulli NB binarizes features at a threshold before fitting; the
    # default threshold of 0.0 would binarize every value in CLF_RECORDS
    # (all positive) to 1, making the classes indistinguishable. Use a
    # threshold that actually separates the two clusters.
    model = mach_learn.BernoulliNaiveBayes(binarize=2.5)
    model.fit(CLF_RECORDS, CLF_TARGETS)
    predictions = model.predict(CLF_RECORDS)
    assert mach_learn.accuracy_score(CLF_TARGETS, predictions) == 1.0


def test_logistic_regression_extras():
    model = mach_learn.LogisticRegression()
    model.fit(CLF_RECORDS, CLF_TARGETS)
    assert model.classes == (0, 1)
    proba = model.predict_proba(CLF_RECORDS)
    assert proba.shape == (6, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.isfinite(model.intercept)
    assert model.coefficients.shape == (2,)


def test_kmeans():
    model = mach_learn.KMeans(n_clusters=2)
    model.fit(CLF_RECORDS)
    labels = model.predict(CLF_RECORDS)
    assert len(set(labels.tolist())) == 2


def test_dbscan():
    model = mach_learn.DBSCAN(eps=1.0, min_samples=2)
    model.fit(CLF_RECORDS)
    assert model.n_clusters() == 2
    labels = model.labels()
    assert labels.shape == (6,)


def test_gaussian_mixture():
    model = mach_learn.GaussianMixture(n_components=2)
    model.fit(CLF_RECORDS)
    labels = model.predict(CLF_RECORDS)
    proba = model.predict_proba(CLF_RECORDS)
    assert labels.shape == (6,)
    assert proba.shape == (6, 2)


def test_pca():
    records = np.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0], [2.0, 1.0, 0.0]]
    )
    pca = mach_learn.PCA(n_components=2)
    projected = pca.fit_transform(records)
    assert projected.shape == (4, 2)
    assert pca.explained_variance_ratio.shape == (2,)
    assert 0.0 <= pca.explained_variance_ratio.sum() <= 1.0 + 1e-9


def test_standard_scaler():
    scaler = mach_learn.StandardScaler()
    scaled = scaler.fit_transform(REG_RECORDS)
    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-9)

    with pytest.raises(RuntimeError):
        mach_learn.StandardScaler().transform(REG_RECORDS)


def test_simple_imputer():
    raw = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
    imputer = mach_learn.SimpleImputer.mean()
    clean = imputer.fit_transform(raw)
    assert not np.isnan(clean).any()
    np.testing.assert_allclose(imputer.fill_values, [3.0, 3.0])


def test_polynomial_features():
    poly = mach_learn.PolynomialFeatures(degree=2)
    expanded = poly.fit_transform(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert expanded.shape == (2, 6)


def test_label_encoder():
    encoder = mach_learn.LabelEncoder()
    encoder.fit(["cat", "dog", "cat", "bird"])
    codes = encoder.transform(["dog", "bird"])
    assert codes.tolist() == [2, 0]
    assert encoder.classes == ["bird", "cat", "dog"]
    assert encoder.inverse_transform(codes.tolist()) == ["dog", "bird"]


def test_one_hot_encoder():
    encoder = mach_learn.OneHotEncoder()
    encoder.fit(["cat", "dog", "bird"])
    onehot = encoder.transform(["dog", "cat"])
    assert onehot.shape == (2, 3)
    assert encoder.classes == ["bird", "cat", "dog"]


def test_classification_metrics():
    actual = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    predicted = np.array([0, 0, 1, 0, 0, 1], dtype=np.int64)
    proba = np.array([0.1, 0.2, 0.8, 0.4, 0.3, 0.9])

    assert 0.0 <= mach_learn.precision_score(actual, predicted) <= 1.0
    assert 0.0 <= mach_learn.recall_score(actual, predicted) <= 1.0
    assert 0.0 <= mach_learn.f1_score(actual, predicted) <= 1.0
    assert mach_learn.roc_auc_score(actual, proba, 1) == 1.0

    counts, classes = mach_learn.confusion_matrix(actual, predicted)
    assert counts.shape == (2, 2)
    assert classes.tolist() == [0, 1]


def test_regression_metrics():
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.1, 1.9, 3.2])
    assert mach_learn.mean_squared_error(actual, predicted) == pytest.approx(
        0.02, abs=1e-9
    )
    assert mach_learn.r2_score(actual, predicted) > 0.9


def test_kfold():
    folds = mach_learn.KFold(n_splits=3, shuffle=True, seed=7).split(9)
    assert len(folds) == 3
    for train_idx, test_idx in folds:
        assert len(train_idx) + len(test_idx) == 9
        assert set(train_idx.tolist()).isdisjoint(test_idx.tolist())


def test_stratified_kfold():
    targets = [0, 0, 0, 1, 1, 1, 1, 1, 1]
    folds = mach_learn.StratifiedKFold(n_splits=3, seed=7).split(targets)
    assert len(folds) == 3
    for train_idx, test_idx in folds:
        assert len(train_idx) + len(test_idx) == 9


def test_manual_cross_validation_with_kfold():
    records = np.arange(9.0).reshape(9, 1)
    targets = records.flatten() * 2 + 1

    scores = []
    for train_idx, test_idx in mach_learn.KFold(n_splits=3, seed=7).split(9):
        model = mach_learn.LinearRegression()
        model.fit(mach_learn.Dataset(records[train_idx], targets[train_idx]))
        predictions = model.predict(records[test_idx])
        scores.append(mach_learn.r2_score(targets[test_idx], predictions))

    assert all(score > 0.99 for score in scores)


@pytest.mark.parametrize(
    "make_model",
    [
        lambda: mach_learn.LinearRegression(),
        lambda: mach_learn.RidgeRegression(alpha=0.5),
        lambda: mach_learn.LassoRegression(alpha=0.1),
        lambda: mach_learn.ElasticNetRegression(alpha=0.1, l1_ratio=0.5),
        lambda: mach_learn.DecisionTreeRegressor(max_depth=1),
        lambda: mach_learn.RandomForestRegressor(n_estimators=10),
        lambda: mach_learn.GradientBoostingRegressor(n_estimators=5, max_depth=1),
    ],
)
def test_regressors_accept_sample_weight(make_model):
    records = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    dataset = mach_learn.Dataset(records, np.array([1.0, 3.0, 2.0, 9.0, 4.0]))
    plain, unit, weighted = make_model(), make_model(), make_model()
    plain.fit(dataset)
    unit.fit(dataset, sample_weight=np.ones(5))
    weighted.fit(dataset, sample_weight=np.array([1.0, 1.0, 1.0, 20.0, 1.0]))
    np.testing.assert_array_equal(plain.predict(records), unit.predict(records))
    assert not np.allclose(plain.predict(records), weighted.predict(records))
    with pytest.raises(ValueError):
        plain.fit(dataset, sample_weight=np.ones(4))


@pytest.mark.parametrize(
    "make_model",
    [
        lambda **options: mach_learn.LogisticRegression(**options),
        lambda **options: mach_learn.DecisionTreeClassifier(max_depth=1, **options),
        lambda **options: mach_learn.RandomForestClassifier(n_estimators=25, **options),
        lambda **options: mach_learn.GradientBoostingClassifier(max_depth=1, **options),
        lambda **options: mach_learn.AdaBoostClassifier(n_estimators=1, **options),
    ],
)
def test_binary_classifiers_accept_weights(make_model):
    # Class 1 is rare, and the point at 1.0 is as likely to be either class.
    records = np.array([[0.0]] * 9 + [[1.0]] * 3 + [[1.0]] * 2)
    targets = np.array([0] * 12 + [1] * 2, dtype=np.int64)
    query = np.array([[1.0]])

    model = make_model()
    model.fit(records, targets)
    assert model.predict(query)[0] == 0
    model.fit(records, targets, sample_weight=np.where(targets == 1, 10.0, 1.0))
    assert model.predict(query)[0] == 1
    balanced = make_model(class_weight="balanced")
    balanced.fit(records, targets)
    assert balanced.predict(query)[0] == 1

    with pytest.raises(ValueError):
        make_model(class_weight="other")


def test_multiclass_gradient_boosting_accepts_weights():
    records = np.array([[0.0]] * 4 + [[1.0]] * 3 + [[1.0]] * 2)
    targets = np.array([0] * 4 + [1] * 3 + [2] * 2, dtype=np.int64)
    model = mach_learn.MulticlassGradientBoostingClassifier(n_estimators=10)
    model.fit(records, targets)
    assert model.predict(np.array([[1.0]]))[0] == 1
    model.fit(records, targets, sample_weight=np.where(targets == 2, 5.0, 1.0))
    assert model.predict(np.array([[1.0]]))[0] == 2


@pytest.mark.parametrize(
    "make_model",
    [
        lambda: mach_learn.GaussianNaiveBayes(),
        lambda: mach_learn.MultinomialNaiveBayes(),
        lambda: mach_learn.BernoulliNaiveBayes(binarize=2.0),
    ],
)
def test_naive_bayes_accepts_sample_weight(make_model):
    weights = np.array([1.0, 2.0, 1.0, 1.0, 3.0, 1.0])
    repeats = weights.astype(int)
    weighted, repeated = make_model(), make_model()
    weighted.fit(CLF_RECORDS, CLF_TARGETS, sample_weight=weights)
    repeated.fit(
        np.repeat(CLF_RECORDS, repeats, axis=0), np.repeat(CLF_TARGETS, repeats)
    )
    np.testing.assert_allclose(
        weighted.predict_proba(CLF_RECORDS), repeated.predict_proba(CLF_RECORDS)
    )
    with pytest.raises(ValueError):
        weighted.fit(CLF_RECORDS, CLF_TARGETS, sample_weight=np.ones(2))


def test_metrics_accept_sample_weight():
    weights = np.array([1.0, 2.0, 1.0, 4.0])
    repeats = weights.astype(int)
    actual = np.array([0, 0, 1, 1], dtype=np.int64)
    predicted = np.array([0, 1, 1, 0], dtype=np.int64)
    scores = np.array([0.1, 0.6, 0.7, 0.4])
    values = np.array([1.0, 2.0, 4.0, 3.0])
    estimates = np.array([1.5, 2.0, 3.0, 5.0])

    def check(metric, left, right, *rest):
        expected = metric(np.repeat(left, repeats), np.repeat(right, repeats), *rest)
        weighted = metric(left, right, *rest, sample_weight=weights)
        np.testing.assert_allclose(weighted, expected)
        assert weighted != metric(left, right, *rest)
        with pytest.raises(ValueError):
            metric(left, right, *rest, sample_weight=np.ones(3))

    for metric in (
        mach_learn.accuracy_score,
        mach_learn.precision_score,
        mach_learn.recall_score,
        mach_learn.f1_score,
    ):
        check(metric, actual, predicted)
    check(mach_learn.mean_squared_error, values, estimates)
    check(mach_learn.r2_score, values, estimates)
    check(mach_learn.roc_auc_score, actual, scores, 1)

    counts, classes = mach_learn.confusion_matrix(
        actual, predicted, sample_weight=weights
    )
    np.testing.assert_array_equal(counts, [[1.0, 2.0], [4.0, 1.0]])
    np.testing.assert_array_equal(classes, [0, 1])
    assert counts.dtype == np.float64
    assert mach_learn.confusion_matrix(actual, predicted)[0].dtype == np.int64


MULTI_RECORDS = np.array(
    [[0.0, 0.1], [0.2, 0.0], [5.0, 0.2], [5.1, 0.0], [0.1, 5.0], [0.0, 5.2]]
)
MULTI_TARGETS = np.array([3, 3, 5, 5, 9, 9], dtype=np.int64)


def test_multiclass_logistic_regression():
    model = mach_learn.MulticlassLogisticRegression(alpha=0.1)
    with pytest.raises(RuntimeError):
        model.predict(MULTI_RECORDS)
    model.fit(MULTI_RECORDS, MULTI_TARGETS)
    np.testing.assert_array_equal(model.predict(MULTI_RECORDS), MULTI_TARGETS)
    np.testing.assert_array_equal(model.classes, [3, 5, 9])
    probabilities = model.predict_proba(MULTI_RECORDS)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    # Each class's probability is its own sigmoid, normalized over classes.
    scores = MULTI_RECORDS @ model.coefficients.T + model.intercepts
    sigmoid = 1 / (1 + np.exp(-scores))
    np.testing.assert_allclose(
        probabilities, sigmoid / sigmoid.sum(axis=1, keepdims=True)
    )

    weights = np.array([1.0, 2.0, 1.0, 1.0, 3.0, 1.0])
    repeats = weights.astype(int)
    weighted = mach_learn.MulticlassLogisticRegression()
    weighted.fit(MULTI_RECORDS, MULTI_TARGETS, sample_weight=weights)
    repeated = mach_learn.MulticlassLogisticRegression()
    repeated.fit(
        np.repeat(MULTI_RECORDS, repeats, axis=0), np.repeat(MULTI_TARGETS, repeats)
    )
    np.testing.assert_allclose(
        weighted.coefficients, repeated.coefficients, rtol=1e-5, atol=1e-7
    )
    balanced = mach_learn.MulticlassLogisticRegression(class_weight="balanced")
    balanced.fit(MULTI_RECORDS[1:], MULTI_TARGETS[1:])
    with pytest.raises(ValueError):
        mach_learn.MulticlassLogisticRegression(alpha=-1.0)


def test_min_max_scaler():
    scaler = mach_learn.MinMaxScaler(feature_range=(-1.0, 1.0))
    with pytest.raises(RuntimeError):
        scaler.transform(REG_RECORDS)
    scaled = scaler.fit_transform(REG_RECORDS)
    low, high = REG_RECORDS.min(axis=0), REG_RECORDS.max(axis=0)
    np.testing.assert_allclose(scaled, 2 * (REG_RECORDS - low) / (high - low) - 1)
    np.testing.assert_allclose(scaler.inverse_transform(scaled), REG_RECORDS)
    np.testing.assert_allclose(scaler.data_min, low)
    np.testing.assert_allclose(scaler.data_max, high)
    with pytest.raises(ValueError):
        mach_learn.MinMaxScaler(feature_range=(1.0, 0.0))


def test_variance_threshold():
    records = np.array([[1.0, 0.0, 2.0], [1.0, 0.1, 4.0], [1.0, 0.2, 9.0]])
    selector = mach_learn.VarianceThreshold()
    np.testing.assert_allclose(selector.fit_transform(records), records[:, 1:])
    np.testing.assert_array_equal(selector.selected_indices, [1, 2])
    np.testing.assert_allclose(selector.variances, records.var(axis=0), atol=1e-12)
    stricter = mach_learn.VarianceThreshold(threshold=1.0)
    np.testing.assert_allclose(stricter.fit_transform(records), records[:, 2:])


def test_select_k_best():
    records = np.array(
        [[0.3, 1.0], [0.1, 1.2], [0.2, 0.9], [0.2, 5.0], [0.3, 5.3], [0.1, 4.9]]
    )
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    selector = mach_learn.SelectKBest(1)
    np.testing.assert_allclose(selector.fit_transform(records, labels), records[:, 1:])
    np.testing.assert_array_equal(selector.selected_indices, [1])
    np.testing.assert_allclose(selector.scores, mach_learn.f_classif(records, labels))

    values = 2 * records[:, 0] + 0.01 * records[:, 1]
    regression = mach_learn.SelectKBest(1, score_func="f_regression")
    regression.fit(records, values)
    np.testing.assert_array_equal(regression.selected_indices, [0])
    np.testing.assert_allclose(
        regression.scores, mach_learn.f_regression(records, values)
    )
    with pytest.raises(ValueError, match="score_func"):
        mach_learn.SelectKBest(1, score_func="chi2")
    with pytest.raises(TypeError):
        selector.fit(records, values)


@pytest.mark.parametrize("weights", [None, np.array([1.0, 2.0, 1.0, 4.0])])
def test_additional_metrics(weights):
    average_weights = np.ones(4) if weights is None else weights
    actual = np.array([1.0, 2.0, 4.0, 3.0])
    predicted = np.array([1.5, 2.0, 3.0, 5.0])
    errors = actual - predicted
    np.testing.assert_allclose(
        mach_learn.root_mean_squared_error(actual, predicted, sample_weight=weights),
        np.sqrt(np.average(errors**2, weights=average_weights)),
    )
    np.testing.assert_allclose(
        mach_learn.mean_absolute_error(actual, predicted, sample_weight=weights),
        np.average(np.abs(errors), weights=average_weights),
    )

    labels = np.array([0, 1, 1, 0], dtype=np.int64)
    positive = np.array([0.2, 0.6, 0.9, 0.7])
    chosen = np.where(labels == 1, positive, 1 - positive)
    log_loss = np.average(-np.log(chosen), weights=average_weights)
    np.testing.assert_allclose(
        mach_learn.binary_log_loss(labels, positive, 1, sample_weight=weights),
        log_loss,
    )
    both = np.column_stack([1 - positive, positive])
    classes = np.array([0, 1], dtype=np.int64)
    np.testing.assert_allclose(
        mach_learn.multiclass_log_loss(labels, both, classes, sample_weight=weights),
        log_loss,
    )

    three = np.array([3, 5, 9, 5], dtype=np.int64)
    probabilities = np.array(
        [[0.6, 0.3, 0.1], [0.5, 0.3, 0.2], [0.1, 0.2, 0.7], [0.3, 0.4, 0.3]]
    )
    one_vs_rest = [
        mach_learn.roc_auc_score(
            (three == label).astype(np.int64),
            probabilities[:, column],
            1,
            sample_weight=weights,
        )
        for column, label in enumerate([3, 5, 9])
    ]
    np.testing.assert_allclose(
        mach_learn.roc_auc_score_ovr(
            three,
            probabilities,
            np.array([3, 5, 9], dtype=np.int64),
            sample_weight=weights,
        ),
        np.mean(one_vs_rest),
    )


def test_classification_report():
    actual = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    predicted = np.array([0, 1, 1, 1, 0], dtype=np.int64)
    report = mach_learn.classification_report(actual, predicted)
    np.testing.assert_array_equal(report.classes, [0, 1, 2])
    np.testing.assert_allclose(report.precision, [1 / 2, 2 / 3, 0])
    np.testing.assert_allclose(report.recall, [1 / 2, 1, 0])
    np.testing.assert_allclose(report.f1, [1 / 2, 4 / 5, 0])
    np.testing.assert_array_equal(report.support, [2, 2, 1])
    assert report.support.dtype == np.int64
    assert report.accuracy == pytest.approx(3 / 5)

    weights = np.array([1.0, 2.0, 1.0, 1.0, 0.5])
    weighted = mach_learn.classification_report(
        actual, predicted, sample_weight=weights
    )
    np.testing.assert_allclose(weighted.support, [3.0, 2.0, 0.5])
    np.testing.assert_allclose(weighted.recall, [1 / 3, 1, 0])


def test_stubs_cover_every_public_name():
    stub = Path(mach_learn.__file__).with_name("__init__.pyi").read_text()
    names = {
        node.name
        for node in ast.parse(stub).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and not node.name.startswith("_")
    }
    assert names == set(mach_learn.__all__)


def _missing_value_data():
    records = np.array([[1.0], [2.0], [3.0], [8.0], [9.0], [10.0], [np.nan], [np.nan]])
    values = np.array([1.0, 1.0, 1.0, 9.0, 9.0, 9.0, 5.0, 5.0])
    return records, values


def test_hist_gradient_boosting_regressor_learns_from_missing_values():
    records, targets = _missing_value_data()
    model = mach_learn.HistGradientBoostingRegressor(min_samples_leaf=1)
    with pytest.raises(RuntimeError):
        model.predict(records)

    model.fit(records, targets)

    np.testing.assert_allclose(model.predict(records), targets, atol=1e-3)
    assert model.n_iterations == 100
    assert len(model.training_losses) == 101
    assert len(model.validation_losses) == 0
    with pytest.raises(TypeError):
        model.fit(records)


def test_hist_gradient_boosting_classifier_and_early_stopping():
    records, values = _missing_value_data()
    targets = values.astype(np.int64)
    model = mach_learn.HistGradientBoostingClassifier(min_samples_leaf=1)
    model.fit(records, targets)

    np.testing.assert_array_equal(model.classes, [1, 5, 9])
    np.testing.assert_array_equal(model.predict(records), targets)
    np.testing.assert_allclose(model.predict_proba(records).sum(axis=1), 1.0)

    records = np.arange(200, dtype=np.float64).reshape(-1, 1)
    stopped = mach_learn.HistGradientBoostingClassifier(
        max_iterations=500, early_stopping=True, patience=3
    )
    stopped.fit(records, (records[:, 0] > 99).astype(np.int64))
    assert stopped.n_iterations < 500
    assert len(stopped.validation_losses) == stopped.n_iterations + 1


def test_hist_gradient_boosting_works_with_cross_validation():
    records = np.arange(60, dtype=np.float64).reshape(-1, 1)
    targets = records[:, 0] * 2.0
    scores = mach_learn.cross_validate(
        lambda: mach_learn.HistGradientBoostingRegressor(min_samples_leaf=2),
        records,
        targets,
        mach_learn.KFold(3),
        mach_learn.r2_score,
    )
    assert len(scores) == 3
