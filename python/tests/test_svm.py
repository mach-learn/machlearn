"""Tests for the support vector machines."""

import numpy as np
import pytest

import mach_learn as ml

RECORDS = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.5],
        [0.5, 1.0],
        [3.0, 3.0],
        [4.0, 2.5],
        [2.5, 4.0],
        [1.8, 1.6],
        [2.0, 2.2],
    ]
)
LABELS = np.array([0, 0, 0, 1, 1, 1, 1, 0])
VALUES = np.array([0.0, 1.2, 1.4, 6.1, 6.4, 6.6, 3.3, 4.1])
QUERIES = np.array([[0.5, 0.5], [2.0, 2.0], [3.5, 3.0]])


def test_classifier_matches_scikit_learn():
    model = ml.SupportVectorClassifier(tolerance=1e-10)
    model.fit(RECORDS, LABELS)
    np.testing.assert_allclose(
        model.decision_function(QUERIES),
        [-1.12608361575544, 0.10481712157281, 1.09136151272107],
        atol=1e-6,
    )
    assert model.predict(QUERIES).tolist() == [0, 1, 1]
    assert model.classes.tolist() == [0, 1]
    assert model.support_vectors.shape == (len(model.support_indices), 2)


def test_classifier_scores_every_pair_of_three_classes():
    model = ml.SupportVectorClassifier(kernel="linear")
    model.fit(RECORDS, np.array([0, 0, 0, 1, 1, 2, 1, 2]))
    assert model.decision_function(QUERIES).shape == (3, 3)


def test_regressor_matches_scikit_learn():
    model = ml.SupportVectorRegressor(kernel="linear", tolerance=1e-10)
    model.fit(ml.Dataset(RECORDS, VALUES))
    np.testing.assert_allclose(
        model.predict(QUERIES),
        [0.91666666668243, 3.96666666663513, 6.44444444433933],
        atol=1e-6,
    )


def test_works_in_a_grid_search_over_a_pipeline():
    def make(c):
        return ml.Pipeline(
            [ml.StandardScaler()], ml.SupportVectorClassifier(c=c)
        )

    result = ml.grid_search(
        make,
        {"c": [0.1, 10.0]},
        RECORDS,
        LABELS,
        ml.StratifiedKFold(2),
        ml.accuracy_score,
        maximize=True,
    )
    assert len(result) == 2


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"c": 0.0}, "C must be"),
        ({"kernel": "cubic"}, "kernel must be"),
        ({"gamma": "wide"}, "gamma must be"),
    ],
)
def test_rejects_invalid_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        ml.SupportVectorClassifier(**arguments)


def test_requires_fit():
    with pytest.raises(RuntimeError, match="fit"):
        ml.SupportVectorRegressor().predict(QUERIES)
