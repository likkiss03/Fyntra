import numpy as np
import pandas as pd
import pytest

from fyntra.scoring.peer_references import (
    select_peer_references
)

from fyntra.scoring.peers import (
    score_industry_peers
)


@pytest.fixture
def industry_index():

    data = pd.DataFrame([
        ["A2019", "A", "001", "2019-01-10", "6021"],
        ["A2022", "A", "001", "2022-01-10", "6021"],
        ["B2020", "B", "002", "2020-01-10", "6021"],
        ["B2021", "B", "002", "2021-01-10", "6021"],
        ["B2022", "B", "002", "2022-01-10", "6021"],
        ["C2021", "C", "003", "2021-01-10", "6021"],
        ["D2021", "D", "004", "2021-01-10", "7372"],
        ["E2023", "E", "005", "2023-01-10", "6021"]
    ], columns=[
        "filing_id",
        "company",
        "cik",
        "filing_date",
        "sic"
    ])

    data["filing_date"] = pd.to_datetime(
        data["filing_date"]
    )

    return data


def test_select_latest_peer_per_company(industry_index):

    peers = select_peer_references(
        industry_index,
        "A2022"
    )

    assert set(peers["filing_id"]) == {
        "B2021",
        "C2021"
    }


def test_temporal_and_company_exclusion(industry_index):

    peers = select_peer_references(
        industry_index,
        "A2022"
    )

    assert not peers["cik"].eq("001").any()

    assert (
        peers["filing_date"]
        < pd.Timestamp("2022-01-10")
    ).all()

    assert peers["sic"].eq("6021").all()


def test_missing_sic(industry_index):

    industry_index.loc[
        industry_index["filing_id"] == "A2022",
        "sic"
    ] = ""

    peers = select_peer_references(
        industry_index,
        "A2022"
    )

    assert peers.empty


def test_latest_filing_industry_classification(
    industry_index
):

    industry_index.loc[
        industry_index["filing_id"] == "B2021",
        "sic"
    ] = "7372"

    peers = select_peer_references(
        industry_index,
        "A2022"
    )

    # We must not fall back to B's older same-SIC filing.
    assert set(peers["filing_id"]) == {"C2021"}


def test_integrated_peer_scoring():

    filing_index = pd.DataFrame([
        ["B2021", "B", "002", "2021-01-10", "6021"],
        ["C2021", "C", "003", "2021-01-10", "6021"],
        ["A2022", "A", "001", "2022-01-10", "6021"]
    ], columns=[
        "filing_id",
        "company",
        "cik",
        "filing_date",
        "sic"
    ])

    filing_index["filing_date"] = pd.to_datetime(
        filing_index["filing_date"]
    )

    chunks = pd.DataFrame({
        "filing_id": ["B2021", "C2021", "A2022"],
        "chunk_id": ["b1", "c1", "a1"]
    })

    embeddings = np.array([
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0]
    ])

    # All companies have no earlier own-company
    # filings in this synthetic test.
    history_evidence = chunks.copy()

    history_evidence["history_status"] = "no_history"

    for mode in ["BP0", "BP1", "BP2"]:
        history_evidence[f"weight_{mode}"] = np.nan

    scores, passages, references = (
        score_industry_peers(
            chunks,
            embeddings,
            filing_index,
            history_evidence,
            minimum_peers=2
        )
    )

    target = scores[
        scores["filing_id"] == "A2022"
    ]

    assert target["status"].eq("scored").all()

    assert target["peer_count"].eq(2).all()

    assert np.allclose(
        target["peer_score"],
        0.5
    )

    assert target["boilerplate_status"].eq(
        "unassessed_no_history"
    ).all()

    assert len(references) == 2

    unavailable = scores[
        scores["filing_id"].isin(
            ["B2021", "C2021"]
        )
    ]

    assert unavailable["peer_score"].isna().all()

    assert len(passages) == 3