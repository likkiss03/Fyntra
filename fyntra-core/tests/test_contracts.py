import pandas as pd
import pytest

from fyntra.contracts import (
    DataValidationError,
    validate_chunks,
    summarize_chunks,
)


@pytest.fixture
def sample_chunks():

    return pd.DataFrame([
        {
            "filing_id": "filing_001",
            "company": "Example Company",
            "filing_date": "2023-01-10",
            "chunk_id": "filing_001_c0001",
            "chunk_number": 1,
            "chunk_text": "Market conditions may change",
            "word_count": 4
        },
        {
            "filing_id": "filing_001",
            "company": "Example Company",
            "filing_date": "2023-01-10",
            "chunk_id": "filing_001_c0002",
            "chunk_number": 2,
            "chunk_text": "Operational risks remain significant",
            "word_count": 4
        }
    ])


def test_valid_chunks(sample_chunks):

    result = validate_chunks(sample_chunks)

    assert len(result) == 2
    assert result["chunk_id"].is_unique


def test_duplicate_chunk_ids(sample_chunks):

    sample_chunks.loc[1, "chunk_id"] = (
        sample_chunks.loc[0, "chunk_id"]
    )

    with pytest.raises(DataValidationError):
        validate_chunks(sample_chunks)


def test_empty_text(sample_chunks):

    sample_chunks.loc[0, "chunk_text"] = ""

    with pytest.raises(DataValidationError):
        validate_chunks(sample_chunks)


def test_invalid_date(sample_chunks):

    sample_chunks.loc[0, "filing_date"] = "invalid"

    with pytest.raises(DataValidationError):
        validate_chunks(sample_chunks)


def test_invalid_word_count(sample_chunks):

    sample_chunks.loc[0, "word_count"] = 100

    with pytest.raises(DataValidationError):
        validate_chunks(sample_chunks)


def test_invalid_chunk_sequence(sample_chunks):

    sample_chunks.loc[1, "chunk_number"] = 5

    with pytest.raises(DataValidationError):
        validate_chunks(sample_chunks)


def test_summary(sample_chunks):

    validated = validate_chunks(sample_chunks)
    summary = summarize_chunks(validated)

    assert summary["total_chunks"] == 2
    assert summary["total_filings"] == 1
    assert summary["total_companies"] == 1
    assert summary["total_words"] == 8