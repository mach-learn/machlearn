"""Tests for the bindings that call back into Python estimators and scorers.

Each Rust function is compared with the same work written out in Python, using
the other bindings, so a mistake in how arguments are passed shows up as a
different number.
"""

import numpy as np
import pytest

import mach_learn as ml

RNG = np.random.default_rng(0)
RECORDS = RNG.normal(size=(60, 3))
VALUES = RECORDS @ np.array([2.0, -1.0, 0.0]) + RNG.normal(scale=0.3, size=60)
LABELS = (RECORDS[:, 0] + 0.5 * RECORDS[:, 1] > 0).astype(np.int64)
WEIGHTS = RNG.integers(1, 5, size=60).astype(float)
CV = ml.KFold(4, shuffle=True, seed=3)


def manual_scores(make_model, records, targets, folds, scorer, weights=None):
    scores = []
    for train, test in folds:
        model = make_model()
        fit_weight = {} if weights is None else {"sample_weight": weights[train]}
        score_weight = {} if weights is None else {"sample_weight": weights[test]}
        if targets.dtype == np.int64:
            model.fit(records[train], targets[train], **fit_weight)
        else:
            model.fit(ml.Dataset(records[train], targets[train]), **fit_weight)
        scores.append(
            scorer(targets[test], model.predict(records[test]), **score_weight)
        )
    return np.array(scores)


@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_cross_validate_matches_a_manual_loop(weights):
    scores = ml.cross_validate(
        ml.LinearRegression, RECORDS, VALUES, CV, ml.r2_score, sample_weight=weights
    )
    expected = manual_scores(
        ml.LinearRegression, RECORDS, VALUES, CV.split(60), ml.r2_score, weights
    )
    np.testing.assert_allclose(scores, expected)

    stratified = ml.StratifiedKFold(3)
    scores = ml.cross_validate(
        ml.LogisticRegression,
        RECORDS,
        LABELS,
        stratified,
        ml.accuracy_score,
        sample_weight=weights,
    )
    expected = manual_scores(
        ml.LogisticRegression,
        RECORDS,
        LABELS,
        stratified.split(LABELS.tolist()),
        ml.accuracy_score,
        weights,
    )
    np.testing.assert_allclose(scores, expected)


def test_cross_validate_works_with_any_python_estimator():
    class MeanRegressor:
        def fit(self, dataset):
            self.mean = dataset.targets.mean()

        def predict(self, records):
            return np.full(len(records), self.mean)

    scores = ml.cross_validate(
        MeanRegressor, RECORDS, VALUES, CV, lambda actual, predicted: predicted[0]
    )
    expected = [VALUES[train].mean() for train, _ in CV.split(60)]
    np.testing.assert_allclose(scores, expected)


def test_python_errors_pass_through_unchanged():
    class CustomError(Exception):
        pass

    def fail(*args, **kwargs):
        raise CustomError("from Python")

    class FailsToPredict(ml_estimator_base()):
        predict = fail

    arguments = (RECORDS, VALUES, CV)
    with pytest.raises(CustomError, match="from Python"):
        ml.cross_validate(fail, *arguments, ml.r2_score)
    with pytest.raises(CustomError, match="from Python"):
        ml.cross_validate(FailsToPredict, *arguments, ml.r2_score)
    with pytest.raises(CustomError, match="from Python"):
        ml.cross_validate(ml.LinearRegression, *arguments, fail)
    with pytest.raises(CustomError, match="from Python"):
        ml.grid_search(
            fail, {"alpha": [1.0]}, *arguments, ml.r2_score, maximize=True
        )
    with pytest.raises(TypeError, match="sample_weight"):
        ml.cross_validate(
            lambda: ml.KNeighborsRegressor(3),
            *arguments,
            ml.r2_score,
            sample_weight=WEIGHTS,
        )


def ml_estimator_base():
    class Base:
        def fit(self, *args, **kwargs):
            pass

    return Base


def test_invalid_arguments():
    with pytest.raises(ValueError, match="StratifiedKFold"):
        ml.cross_validate(
            ml.LinearRegression, RECORDS, VALUES, ml.StratifiedKFold(3), ml.r2_score
        )
    with pytest.raises(TypeError, match="int64"):
        ml.cross_validate(
            ml.LogisticRegression,
            RECORDS,
            LABELS.astype(np.int32),
            CV,
            ml.accuracy_score,
        )
    # A classifier that returns floats for integer targets.
    with pytest.raises(TypeError, match="same type"):
        base = ml_estimator_base()
        base.predict = lambda self, records: np.zeros(len(records))
        ml.cross_validate(base, RECORDS, LABELS, CV, ml.accuracy_score)
    # Not a finite score.
    with pytest.raises(ValueError):
        ml.cross_validate(
            ml.LinearRegression, RECORDS, VALUES, CV, lambda *_: float("nan")
        )
    with pytest.raises(TypeError, match="maximize"):
        ml.grid_search(
            ml.RidgeRegression, {"alpha": [1.0]}, RECORDS, VALUES, CV, ml.r2_score
        )
    with pytest.raises(TypeError, match="not a string"):
        ml.grid_search(
            ml.RidgeRegression,
            {"alpha": "1.0"},
            RECORDS,
            VALUES,
            CV,
            ml.r2_score,
            maximize=True,
        )


@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_grid_search_ranks_by_cross_validated_score(weights):
    alphas = [0.01, 1.0, 100.0]
    result = ml.grid_search(
        ml.RidgeRegression,
        {"alpha": alphas, "fit_intercept": [True, False]},
        RECORDS,
        VALUES,
        CV,
        ml.mean_squared_error,
        maximize=False,
        sample_weight=weights,
    )
    assert len(result) == 6
    assert [entry.rank for entry in result.entries] == [1, 2, 3, 4, 5, 6]
    means = [entry.mean_score for entry in result.entries]
    assert means == sorted(means)
    assert result.best.params == result.entries[0].params
    for entry in result.entries:
        expected = manual_scores(
            lambda: ml.RidgeRegression(**entry.params),
            RECORDS,
            VALUES,
            CV.split(60),
            ml.mean_squared_error,
            weights,
        )
        np.testing.assert_allclose(entry.scores, expected)
        np.testing.assert_allclose(entry.mean_score, expected.mean())

    reversed_ranking = ml.grid_search(
        ml.RidgeRegression,
        {"alpha": alphas},
        RECORDS,
        VALUES,
        CV,
        ml.mean_squared_error,
        maximize=True,
    )
    assert reversed_ranking.best.params == {"alpha": 100.0}


def test_grid_search_keeps_python_values_as_they_are():
    seen = []

    def make_tree(max_depth, marker):
        seen.append((max_depth, marker))
        return ml.DecisionTreeClassifier(max_depth=max_depth)

    marker = object()
    result = ml.grid_search(
        make_tree,
        {"max_depth": np.array([None, 1], dtype=object), "marker": [marker]},
        RECORDS,
        LABELS,
        CV,
        ml.accuracy_score,
        maximize=True,
    )
    assert {depth for depth, _ in seen} == {None, 1}
    assert all(value is marker for _, value in seen)
    assert result.best.params["marker"] is marker


def test_randomized_search_samples_the_grid():
    def run(seed):
        return ml.randomized_search(
            ml.RidgeRegression,
            {"alpha": np.logspace(-3, 3, 20)},
            RECORDS,
            VALUES,
            CV,
            ml.r2_score,
            n_iter=5,
            maximize=True,
            seed=seed,
        )

    def alphas(result):
        return [entry.params["alpha"] for entry in result.entries]

    result = run(1)
    assert len(result) == len(set(alphas(result))) == 5
    assert alphas(result) == alphas(run(1))
    assert set(alphas(result)) != set(alphas(run(2)))


def test_learning_curve():
    sizes = [10, 30, 45]
    train_scores, test_scores = ml.learning_curve(
        ml.LinearRegression, sizes, RECORDS, VALUES, CV, ml.r2_score
    )
    assert train_scores.shape == test_scores.shape == (3, 4)
    for column, (train, test) in enumerate(CV.split(60)):
        for row, size in enumerate(sizes):
            subset = train[:size]
            model = ml.LinearRegression()
            model.fit(ml.Dataset(RECORDS[subset], VALUES[subset]))
            np.testing.assert_allclose(
                [train_scores[row, column], test_scores[row, column]],
                [
                    ml.r2_score(VALUES[subset], model.predict(RECORDS[subset])),
                    ml.r2_score(VALUES[test], model.predict(RECORDS[test])),
                ],
            )


def test_validation_curve():
    depths = [1, 3, None]
    train_scores, test_scores = ml.validation_curve(
        ml.DecisionTreeClassifier,
        "max_depth",
        depths,
        RECORDS,
        LABELS,
        CV,
        ml.accuracy_score,
    )
    assert train_scores.shape == (3, 4)
    np.testing.assert_allclose(train_scores[2], 1.0)
    for row, depth in enumerate(depths):
        expected = manual_scores(
            lambda: ml.DecisionTreeClassifier(max_depth=depth),
            RECORDS,
            LABELS,
            CV.split(60),
            ml.accuracy_score,
        )
        np.testing.assert_allclose(test_scores[row], expected)


@pytest.mark.parametrize(
    "scorer, maximize", [(ml.r2_score, True), (ml.mean_squared_error, False)]
)
def test_permutation_importance(scorer, maximize):
    model = ml.LinearRegression()
    model.fit(ml.Dataset(RECORDS, VALUES))
    result = ml.permutation_importance(
        model, RECORDS, VALUES, scorer, maximize=maximize, n_repeats=8
    )
    assert result.importances.shape == (3, 8)
    np.testing.assert_allclose(result.importances_mean, result.importances.mean(axis=1))
    np.testing.assert_allclose(result.importances_std, result.importances.std(axis=1))
    first, second, unused = result.importances_mean
    assert first > second > abs(unused)


def test_pipeline_matches_its_steps_done_by_hand():
    scaler = ml.StandardScaler()
    features = ml.PolynomialFeatures(2)
    expected = features.fit_transform(scaler.fit_transform(RECORDS))
    model = ml.RidgeRegression(1.0)
    model.fit(ml.Dataset(expected, VALUES))

    def make(estimator=None):
        return ml.Pipeline([ml.StandardScaler(), ml.PolynomialFeatures(2)], estimator)

    transformer = make()
    np.testing.assert_allclose(transformer.fit_transform(RECORDS), expected)
    np.testing.assert_allclose(transformer.transform(RECORDS), expected)

    for arguments in [(ml.Dataset(RECORDS, VALUES),), (RECORDS, VALUES)]:
        pipeline = make(ml.RidgeRegression(1.0))
        pipeline.fit(*arguments)
        np.testing.assert_allclose(pipeline.predict(RECORDS), model.predict(expected))
        np.testing.assert_allclose(pipeline.transform(RECORDS), expected)
    assert len(pipeline.steps) == 2
    assert isinstance(pipeline.estimator, ml.RidgeRegression)


def test_pipeline_fills_missing_values_and_nests():
    records = RECORDS.copy()
    records[::7, 1] = np.nan
    inner = ml.Pipeline([ml.SimpleImputer.median(), ml.MinMaxScaler()])
    pipeline = ml.Pipeline([inner], ml.LogisticRegression())
    pipeline.fit(records, LABELS)
    probabilities = pipeline.predict_proba(records)
    assert probabilities.shape == (60, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert ml.accuracy_score(LABELS, pipeline.predict(records)) > 0.7


def test_pipeline_ignores_zero_weight_rows():
    weights = WEIGHTS.copy()
    weights[::3] = 0.0
    kept = weights > 0
    weighted = ml.Pipeline([ml.StandardScaler()], ml.LogisticRegression())
    weighted.fit(RECORDS, LABELS, sample_weight=weights)
    dropped = ml.Pipeline([ml.StandardScaler()], ml.LogisticRegression())
    dropped.fit(RECORDS[kept], LABELS[kept], sample_weight=weights[kept])
    np.testing.assert_allclose(
        weighted.predict_proba(RECORDS), dropped.predict_proba(RECORDS)
    )


def test_pipeline_learns_only_from_training_rows_when_cross_validated():
    def make(alpha=1.0):
        return ml.Pipeline([ml.StandardScaler()], ml.RidgeRegression(alpha))

    scores = ml.cross_validate(make, RECORDS, VALUES, CV, ml.r2_score)
    expected = []
    for train, test in CV.split(60):
        scaler, model = ml.StandardScaler(), ml.RidgeRegression(1.0)
        model.fit(ml.Dataset(scaler.fit_transform(RECORDS[train]), VALUES[train]))
        predictions = model.predict(scaler.transform(RECORDS[test]))
        expected.append(ml.r2_score(VALUES[test], predictions))
    np.testing.assert_allclose(scores, expected)

    result = ml.grid_search(
        make, {"alpha": [0.1, 1e4]}, RECORDS, VALUES, CV, ml.r2_score, maximize=True
    )
    assert result.best.params == {"alpha": 0.1}


def test_pipeline_rejects_misuse():
    with pytest.raises(TypeError, match="fit_transform"):
        ml.Pipeline([ml.LinearRegression()])
    with pytest.raises(TypeError, match="predict"):
        ml.Pipeline([], ml.StandardScaler())
    with pytest.raises(ValueError, match="needs targets"):
        ml.Pipeline([], ml.LinearRegression()).fit(RECORDS)
    with pytest.raises(ValueError, match="which has its own"):
        ml.Pipeline([], ml.LinearRegression()).fit(
            ml.Dataset(RECORDS, VALUES), VALUES
        )
    with pytest.raises(ValueError, match="59 targets"):
        ml.Pipeline([], ml.LogisticRegression()).fit(RECORDS, LABELS[1:])
    with pytest.raises(ValueError):
        ml.Pipeline([], ml.LogisticRegression()).fit(
            RECORDS, LABELS, sample_weight=np.zeros(60)
        )
    with pytest.raises(TypeError, match="with an estimator"):
        ml.Pipeline([ml.StandardScaler()]).predict(RECORDS)
    with pytest.raises(TypeError, match="without an estimator"):
        ml.Pipeline([], ml.LinearRegression()).fit_transform(RECORDS)
    with pytest.raises(RuntimeError):
        ml.Pipeline([ml.StandardScaler()]).transform(RECORDS)


THREE = np.digitize(VALUES, np.quantile(VALUES, [1 / 3, 2 / 3])).astype(np.int64) * 5 - 5
STRATIFIED = ml.StratifiedKFold(3, shuffle=True, seed=1)


def manual_probability_scores(make_model, targets, scorer, weights=None):
    scores = []
    for train, test in STRATIFIED.split(targets.tolist()):
        fit_weight = {} if weights is None else {"sample_weight": weights[train]}
        score_weight = {} if weights is None else {"sample_weight": weights[test]}
        model = make_model()
        model.fit(RECORDS[train], targets[train], **fit_weight)
        probabilities = model.predict_proba(RECORDS[test])
        classes = np.array(model.classes)
        scores.append(scorer(targets[test], probabilities, classes, **score_weight))
    return np.array(scores)


@pytest.mark.parametrize("weights", [None, WEIGHTS])
@pytest.mark.parametrize("scorer", [ml.roc_auc_score_ovr, ml.multiclass_log_loss])
@pytest.mark.parametrize(
    ("kind", "targets"),
    [
        (ml.LogisticRegression, LABELS),
        (ml.GradientBoostingClassifier, LABELS),
        (ml.AdaBoostClassifier, LABELS),
        (ml.DecisionTreeClassifier, THREE),
        (ml.RandomForestClassifier, THREE),
        (ml.MulticlassLogisticRegression, THREE),
        (ml.MulticlassGradientBoostingClassifier, THREE),
        (ml.GaussianNaiveBayes, THREE),
        (ml.BernoulliNaiveBayes, THREE),
    ],
)
def test_probability_scores_match_a_manual_loop(kind, targets, scorer, weights):
    scores = ml.cross_validate(
        kind, RECORDS, targets, STRATIFIED, scorer, sample_weight=weights, probabilities=True
    )
    expected = manual_probability_scores(kind, targets, scorer, weights)
    np.testing.assert_allclose(scores, expected)


def test_binary_probability_metrics_agree():
    def positive_class(metric):
        return lambda actual, probabilities, classes: metric(
            actual, probabilities[:, 1], classes[1]
        )

    def scores(scorer):
        return ml.cross_validate(
            ml.LogisticRegression, RECORDS, LABELS, STRATIFIED, scorer, probabilities=True
        )

    np.testing.assert_allclose(
        scores(positive_class(ml.roc_auc_score)), scores(ml.roc_auc_score_ovr)
    )
    np.testing.assert_allclose(
        scores(positive_class(ml.binary_log_loss)), scores(ml.multiclass_log_loss)
    )


@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_searches_rank_by_probability_score(weights):
    arguments = (ml.DecisionTreeClassifier, {"max_depth": [1, 2, 8]}, RECORDS, THREE)
    options = {"maximize": False, "sample_weight": weights, "probabilities": True}
    result = ml.grid_search(*arguments, STRATIFIED, ml.multiclass_log_loss, **options)
    for entry in result.entries:
        expected = manual_probability_scores(
            lambda: ml.DecisionTreeClassifier(**entry.params),
            THREE,
            ml.multiclass_log_loss,
            weights,
        )
        np.testing.assert_allclose(entry.scores, expected)
    means = [entry.mean_score for entry in result.entries]
    assert means == sorted(means)
    assert means[0] < means[-1]

    sampled = ml.randomized_search(
        *arguments, STRATIFIED, ml.multiclass_log_loss, n_iter=3, **options
    )
    assert sampled.best.params == result.best.params


def test_curves_and_importance_use_probabilities():
    scorer = ml.multiclass_log_loss
    expected = manual_probability_scores(ml.GaussianNaiveBayes, THREE, scorer)
    arguments = (RECORDS, THREE, STRATIFIED, scorer)
    _, test = ml.learning_curve(
        ml.GaussianNaiveBayes, [20, 40], *arguments, probabilities=True
    )
    np.testing.assert_allclose(test[1], expected)
    _, test = ml.validation_curve(
        ml.GaussianNaiveBayes, "var_smoothing", [1e-9, 1.0], *arguments, probabilities=True
    )
    np.testing.assert_allclose(test[0], expected)

    model = ml.GaussianNaiveBayes()
    model.fit(RECORDS, THREE)
    importance = ml.permutation_importance(
        model, RECORDS, THREE, scorer, maximize=False, probabilities=True
    )
    # The third feature is noise.
    assert importance.importances_mean.argmin() == 2


def test_pipeline_probabilities_and_classes():
    def make():
        return ml.Pipeline([ml.StandardScaler()], ml.LogisticRegression())

    scores = ml.cross_validate(
        make, RECORDS, LABELS, STRATIFIED, ml.roc_auc_score_ovr, probabilities=True
    )
    expected = manual_probability_scores(make, LABELS, ml.roc_auc_score_ovr)
    np.testing.assert_allclose(scores, expected)

    model = make()
    with pytest.raises(RuntimeError, match="fit"):
        model.classes
    model.fit(RECORDS, LABELS)
    assert model.classes.tolist() == [0, 1]
    assert not hasattr(ml.Pipeline([ml.StandardScaler()]), "classes")


def test_probabilities_work_with_any_python_classifier():
    class Prior(ml_estimator_base()):
        def fit(self, records, targets):
            self.classes_, counts = np.unique(targets, return_counts=True)
            self.shares = counts / counts.sum()

        def predict_proba(self, records):
            return np.tile(self.shares, (len(records), 1))

    def scorer(actual, probabilities, classes):
        assert classes.tolist() == [-5, 0, 5]
        assert probabilities.shape == (len(actual), 3)
        return probabilities[0, 0]

    scores = ml.cross_validate(
        Prior, RECORDS, THREE, STRATIFIED, scorer, probabilities=True
    )
    assert scores == pytest.approx([1 / 3] * 3, abs=0.02)

    Prior.predict_proba = lambda self, records: np.zeros(len(records))
    with pytest.raises(TypeError, match="two-dimensional"):
        ml.cross_validate(Prior, RECORDS, THREE, STRATIFIED, scorer, probabilities=True)


def test_probabilities_reject_unsuitable_arguments():
    with pytest.raises(ValueError, match="integer class targets"):
        ml.cross_validate(
            ml.LinearRegression, RECORDS, VALUES, CV, ml.r2_score, probabilities=True
        )
    with pytest.raises(AttributeError, match="predict_proba"):
        ml.cross_validate(
            lambda: ml.KNeighborsClassifier(3),
            RECORDS,
            LABELS,
            CV,
            ml.roc_auc_score_ovr,
            probabilities=True,
        )


GROUPS = RNG.integers(0, 9, size=60)


def test_group_k_fold_keeps_groups_together():
    folds = ml.GroupKFold(3).split(GROUPS)
    for train, test in folds:
        assert not set(GROUPS[train]) & set(GROUPS[test])
        assert len(train) + len(test) == 60
    tested = np.concatenate([test for _, test in folds])
    assert sorted(tested) == list(range(60))

    # Names, lists, and arrays all give the same folds.
    names = np.array([f"g{group}" for group in GROUPS])
    for groups in (GROUPS.tolist(), GROUPS.astype(np.int32), names, names.tolist()):
        for (train, test), (other_train, other_test) in zip(
            folds, ml.GroupKFold(3).split(groups)
        ):
            np.testing.assert_array_equal(train, other_train)
            np.testing.assert_array_equal(test, other_test)


def test_time_series_split_trains_on_the_past():
    folds = ml.TimeSeriesSplit(3).split(9)
    assert [(train.tolist(), test.tolist()) for train, test in folds] == [
        ([0, 1, 2], [3, 4]),
        ([0, 1, 2, 3, 4], [5, 6]),
        ([0, 1, 2, 3, 4, 5, 6], [7, 8]),
    ]
    folds = ml.TimeSeriesSplit(2, max_train_size=3, test_size=1, gap=2).split(8)
    assert [(train.tolist(), test.tolist()) for train, test in folds] == [
        ([1, 2, 3], [6]),
        ([2, 3, 4], [7]),
    ]


@pytest.mark.parametrize("weights", [None, WEIGHTS])
@pytest.mark.parametrize(
    ("cv", "options", "folds"),
    [
        (ml.GroupKFold(3), {"groups": GROUPS}, ml.GroupKFold(3).split(GROUPS)),
        (ml.TimeSeriesSplit(4, gap=1), {}, ml.TimeSeriesSplit(4, gap=1).split(60)),
    ],
)
def test_model_selection_uses_group_and_time_folds(cv, options, folds, weights):
    arguments = (RECORDS, VALUES, cv, ml.r2_score)
    expected = manual_scores(
        lambda: ml.RidgeRegression(1.0), RECORDS, VALUES, folds, ml.r2_score, weights
    )
    scores = ml.cross_validate(
        lambda: ml.RidgeRegression(1.0), *arguments, sample_weight=weights, **options
    )
    np.testing.assert_allclose(scores, expected)
    for search, extra in [(ml.grid_search, {}), (ml.randomized_search, {"n_iter": 1})]:
        result = search(
            ml.RidgeRegression,
            {"alpha": [1.0]},
            *arguments,
            maximize=True,
            sample_weight=weights,
            **extra,
            **options,
        )
        np.testing.assert_allclose(result.best.scores, expected)
    if weights is None:
        _, test = ml.validation_curve(
            ml.RidgeRegression, "alpha", [1.0], *arguments, **options
        )
        np.testing.assert_allclose(test[0], expected)
        train, _ = ml.learning_curve(ml.LinearRegression, [5, 10], *arguments, **options)
        assert train.shape == (2, len(folds))


def test_group_and_time_splits_reject_unsuitable_arguments():
    arguments = (ml.LinearRegression, RECORDS, VALUES)
    with pytest.raises(ValueError, match="needs the groups"):
        ml.cross_validate(*arguments, ml.GroupKFold(3), ml.r2_score)
    with pytest.raises(ValueError, match="only be used with GroupKFold"):
        ml.cross_validate(*arguments, CV, ml.r2_score, groups=GROUPS)
    with pytest.raises(ValueError, match="60 rows but 59 groups"):
        ml.cross_validate(*arguments, ml.GroupKFold(3), ml.r2_score, groups=GROUPS[1:])
    with pytest.raises(ValueError, match="distinct groups"):
        ml.GroupKFold(3).split([1, 1, 2])
    for groups in ([0.5, 1.5], "abc", GROUPS.reshape(30, 2)):
        with pytest.raises(TypeError, match="integers or strings"):
            ml.GroupKFold(2).split(groups)
    with pytest.raises(ValueError):
        ml.GroupKFold(1)
    with pytest.raises(ValueError):
        ml.TimeSeriesSplit(3, test_size=0)
    with pytest.raises(ValueError, match="samples are required"):
        ml.TimeSeriesSplit(3, gap=5).split(6)


def test_model_selection_accepts_missing_values():
    records = RECORDS.copy()
    records[::7, 0] = np.nan
    make_model = ml.HistGradientBoostingRegressor

    scores = ml.cross_validate(make_model, records, VALUES, CV, ml.r2_score)
    expected = []
    for train, test in CV.split(60):
        model = make_model()
        model.fit(records[train], VALUES[train])
        expected.append(ml.r2_score(VALUES[test], model.predict(records[test])))
    np.testing.assert_allclose(scores, expected)

    result = ml.grid_search(
        make_model,
        {"min_samples_leaf": [2, 10]},
        records,
        VALUES,
        CV,
        ml.r2_score,
        maximize=True,
    )
    assert len(result) == 2

    train_scores, _ = ml.learning_curve(
        make_model, [20, 40], records, VALUES, CV, ml.r2_score
    )
    assert train_scores.shape == (2, 4)

    model = make_model()
    model.fit(records, VALUES)
    importance = ml.permutation_importance(
        model, records, VALUES, ml.r2_score, maximize=True
    )
    assert importance.importances.shape == (3, 5)


def test_a_pipeline_imputes_missing_values_in_every_fold():
    records = RECORDS.copy()
    records[::7, 0] = np.nan

    def make_model():
        return ml.Pipeline([ml.SimpleImputer.mean()], ml.LinearRegression())

    scores = ml.cross_validate(make_model, records, VALUES, CV, ml.r2_score)

    expected = []
    for train, test in CV.split(60):
        model = make_model()
        model.fit(records[train], VALUES[train])
        expected.append(ml.r2_score(VALUES[test], model.predict(records[test])))
    np.testing.assert_allclose(scores, expected)


def test_missing_values_do_not_allow_infinity():
    records = RECORDS.copy()
    records[0, 0] = np.nan
    records[1, 0] = np.inf

    with pytest.raises(ValueError):
        ml.cross_validate(
            ml.HistGradientBoostingRegressor, records, VALUES, CV, ml.r2_score
        )
