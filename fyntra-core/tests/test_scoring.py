import numpy as np
import pandas as pd
import pytest

from fyntra.contracts import DataValidationError

from fyntra.scoring.similarity import (
    nearest_reference_matches
)

from fyntra.boilerplate.weights import (
    calculate_weights,
    weighted_anomaly_score
)

from fyntra.scoring.history import (
    score_company_history
)


def test_identical_vectors():

    vectors = np.array([[1.0, 0.0]])

    similarity, deviation, indices = (
        nearest_reference_matches(vectors, vectors)
    )

    assert similarity[0] == pytest.approx(1.0)
    assert deviation[0] == pytest.approx(0.0)
    assert indices[0] == 0


def test_orthogonal_vectors():

    target = np.array([[1.0, 0.0]])

    reference = np.array([[0.0, 1.0]])

    similarity, deviation, _ = (
        nearest_reference_matches(target, reference)
    )

    assert similarity[0] == pytest.approx(0.0)
    assert deviation[0] == pytest.approx(0.5)


def test_invalid_vectors():

    target = np.array([[np.nan, 0.0]])

    reference = np.array([[1.0, 0.0]])

    with pytest.raises(DataValidationError):

        nearest_reference_matches(
            target,
            reference
        )


def test_boilerplate_modes():

    similarities = np.array([1.0, 0.8, 0.2])

    exact = np.array([True, False, False])

    bp0 = calculate_weights(
        similarities, exact, "BP0", 0.5
    )

    bp1 = calculate_weights(
        similarities, exact, "BP1", 0.5
    )

    bp2 = calculate_weights(
        similarities, exact, "BP2", 0.5
    )

    np.testing.assert_allclose(
        bp0, [1.0, 1.0, 1.0]
    )

    np.testing.assert_allclose(
        bp1, [0.5, 1.0, 1.0]
    )

    np.testing.assert_allclose(
        bp2, [0.5, 0.6, 0.9]
    )


def test_weighted_anomaly_score():

    deviations = np.array([0.0, 0.5])

    weights = np.array([0.5, 1.0])

    score = weighted_anomaly_score(
        deviations, weights
    )

    assert score == pytest.approx(1 / 3)


def test_zero_weight():

    score = weighted_anomaly_score(
        np.array([0.0, 0.5]),
        np.array([0.0, 0.0])
    )

    assert np.isnan(score)


def test_integrated_history_scoring():

    chunks = pd.DataFrame({
        "filing_id": ["A2019", "A2020", "A2020"],
        "chunk_id": ["c1", "c2", "c3"],
        "text_sha256": ["same", "same", "new"]
    })

    embeddings = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    filing_index = pd.DataFrame({
        "filing_id": ["A2019", "A2020"],
        "company": ["Company A", "Company A"],
        "cik": ["0000000001", "0000000001"],
        "filing_date": pd.to_datetime([
            "2019-01-10",
            "2020-01-10"
        ])
    })

    scores, passages = score_company_history(
        chunks,
        embeddings,
        filing_index,
        strength=0.5
    )

    early = scores[
        scores["filing_id"] == "A2019"
    ]

    assert early["historical_score"].isna().all()

    current = scores[
        scores["filing_id"] == "A2020"
    ].set_index("configuration")

    assert current.loc[
        "BP0", "historical_score"
    ] == pytest.approx(0.25)

    assert current.loc[
        "BP1", "historical_score"
    ] == pytest.approx(1 / 3)

    assert current.loc[
        "BP2", "historical_score"
    ] == pytest.approx(1 / 3)

    evidence = passages[
        passages["filing_id"] == "A2020"
    ]

    for mode in ["BP0", "BP1", "BP2"]:

        assert evidence[
            f"contribution_{mode}"
        ].sum() == pytest.approx(
            current.loc[mode, "historical_score"]
        )