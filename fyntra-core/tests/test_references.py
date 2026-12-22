import pandas as pd
import pytest

from fyntra.contracts import DataValidationError

from fyntra.scoring.references import (
    build_filing_index,
    select_history_reference,
    build_history_pairs,
)


@pytest.fixture
def filing_index():

    df = pd.DataFrame([
        ["A2019", "Company A", "0000000001", "2019-01-10"],
        ["A2020", "Company A", "0000000001", "2020-01-10"],
        ["A2021", "Company A", "0000000001", "2021-01-10"],
        ["A2022", "Company A", "0000000001", "2022-01-10"],
        ["B2020", "Company B", "0000000002", "2020-01-10"],
    ], columns=[
        "filing_id",
        "company",
        "cik",
        "filing_date"
    ])

    df["filing_date"] = pd.to_datetime(
        df["filing_date"]
    )

    return df


def test_latest_previous_filing(filing_index):

    reference = select_history_reference(
        filing_index,
        "A2021"
    )

    assert reference["filing_id"] == "A2020"


def test_no_history(filing_index):

    reference = select_history_reference(
        filing_index,
        "A2019"
    )

    assert reference is None


def test_excludes_other_companies(filing_index):

    reference = select_history_reference(
        filing_index,
        "B2020"
    )

    assert reference is None


def test_future_filing_excluded(filing_index):

    reference = select_history_reference(
        filing_index,
        "A2020"
    )

    assert reference["filing_id"] == "A2019"


def test_same_date_excluded(filing_index):

    extra = filing_index.iloc[[1]].copy()

    extra["filing_id"] = "A2020_EXTRA"

    data = pd.concat(
        [filing_index, extra],
        ignore_index=True
    )

    reference = select_history_reference(
        data,
        "A2020"
    )

    assert reference["filing_id"] == "A2019"


def test_unknown_target(filing_index):

    with pytest.raises(DataValidationError):

        select_history_reference(
            filing_index,
            "UNKNOWN"
        )


def test_history_pairs(filing_index):

    result = build_history_pairs(filing_index)

    assert len(result) == 5

    counts = result["history_status"].value_counts()

    assert counts["available"] == 3
    assert counts["no_history"] == 2


def test_metadata_alignment(filing_index):

    chunks = filing_index[
        ["filing_id", "company", "filing_date"]
    ]

    metadata = filing_index[
        ["filing_id", "cik", "filing_date"]
    ]

    result = build_filing_index(
        chunks,
        metadata
    )

    assert len(result) == 5
    assert result["cik"].notna().all()