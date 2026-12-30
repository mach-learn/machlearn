"""Tests for ``ColumnTransformer``."""

import numpy as np
import pytest

import mach_learn as ml

RECORDS = np.array(
    [[1.0, 5.0, 10.0], [3.0, 6.0, 30.0], [5.0, 8.0, 20.0], [7.0, 9.0, 40.0]]
)


def test_matches_its_transformers_done_by_hand():
    transformer = ml.ColumnTransformer(
        [([2], ml.MinMaxScaler()), ([0], ml.StandardScaler())],
        remainder="passthrough",
    )
    expected = np.hstack(
        [
            ml.MinMaxScaler().fit_transform(RECORDS[:, [2]]),
            ml.StandardScaler().fit_transform(RECORDS[:, [0]]),
            RECORDS[:, [1]],
        ]
    )
    np.testing.assert_allclose(transformer.fit_transform(RECORDS), expected)
    np.testing.assert_allclose(transformer.transform(RECORDS), expected)
    assert transformer.remainder == "passthrough"
    assert [columns for columns, _ in transformer.transformers] == [[2], [0]]


def test_drops_the_remainder_by_default():
    transformer = ml.ColumnTransformer([([1], ml.StandardScaler())])
    transformer.fit(RECORDS)
    assert transformer.transform(RECORDS).shape == (4, 1)


def test_works_as_a_pipeline_step():
    records = RECORDS.copy()
    records[1, 1] = np.nan
    pipeline = ml.Pipeline(
        [
            ml.ColumnTransformer(
                [([0], ml.StandardScaler())], remainder="passthrough"
            ),
            ml.SimpleImputer.mean(),
        ],
        ml.RidgeRegression(1.0),
    )
    pipeline.fit(records, np.arange(4.0))
    assert pipeline.predict(records).shape == (4,)


@pytest.mark.parametrize(
    ("transformers", "message"),
    [
        ([([], ml.StandardScaler())], "at least one column"),
        ([([3], ml.StandardScaler())], "out of range"),
        ([], "at least one feature"),
    ],
)
def test_rejects_invalid_selections(transformers, message):
    with pytest.raises(ValueError, match=message):
        ml.ColumnTransformer(transformers).fit(RECORDS)


def test_rejects_invalid_arguments():
    scaler = ml.StandardScaler()
    with pytest.raises(ValueError, match="own transformer"):
        ml.ColumnTransformer([([0], scaler), ([1], scaler)])
    with pytest.raises(ValueError, match="remainder"):
        ml.ColumnTransformer([], remainder="keep")
    with pytest.raises(TypeError, match="fit_transform"):
        ml.ColumnTransformer([([0], object())])


def test_requires_a_successful_fit_and_the_same_width():
    transformer = ml.ColumnTransformer([([0], ml.StandardScaler())])
    with pytest.raises(RuntimeError, match="fit"):
        transformer.transform(RECORDS)
    transformer.fit(RECORDS)
    with pytest.raises(ValueError, match="expected 3 features"):
        transformer.transform(RECORDS[:, :2])


def test_one_hot_encodes_selected_columns():
    records = np.array([[10.0, 1.0], [30.0, 2.0]])
    encoder = ml.ColumnOneHotEncoder()
    transformer = ml.ColumnTransformer(
        [([1], encoder)], remainder="passthrough"
    )
    np.testing.assert_allclose(
        transformer.fit_transform(records), [[1.0, 0.0, 10.0], [0.0, 1.0, 30.0]]
    )
    np.testing.assert_allclose(encoder.categories[0], [1.0, 2.0])


def test_one_hot_unknown_categories():
    training = np.array([[1.0], [2.0]])
    unseen = np.array([[9.0]])
    strict = ml.ColumnOneHotEncoder()
    with pytest.raises(RuntimeError, match="fit"):
        strict.transform(unseen)
    strict.fit(training)
    with pytest.raises(ValueError, match="not observed"):
        strict.transform(unseen)

    lenient = ml.ColumnOneHotEncoder(drop_first=True, handle_unknown="ignore")
    lenient.fit(training)
    np.testing.assert_allclose(lenient.transform(unseen), [[0.0]])
    with pytest.raises(ValueError, match="handle_unknown"):
        ml.ColumnOneHotEncoder(handle_unknown="skip")
