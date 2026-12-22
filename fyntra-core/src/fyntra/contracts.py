"""Data contracts and validation for Fyntra."""

from pathlib import Path

import pandas as pd


class DataValidationError(ValueError):
    """Raised when model input violates the data contract."""


REQUIRED_CHUNK_COLUMNS = {
    "filing_id",
    "company",
    "filing_date",
    "chunk_id",
    "chunk_number",
    "chunk_text",
    "word_count",
}


def validate_chunks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate chunk-level data before model processing.

    The original row order is preserved because previously
    generated embeddings may depend on that order.
    """

    data = df.copy()

    missing_columns = REQUIRED_CHUNK_COLUMNS - set(data.columns)

    if missing_columns:
        raise DataValidationError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise DataValidationError("Chunk dataset is empty.")

    # Validate required text fields.
    for column in [
        "filing_id",
        "company",
        "chunk_id",
        "chunk_text"
    ]:
        missing = (
            data[column].isna()
            | data[column].astype(str).str.strip().eq("")
        )

        if missing.any():
            raise DataValidationError(
                f"Missing or empty values in {column}"
            )

    # Validate unique chunk identifiers.
    if data["chunk_id"].duplicated().any():
        raise DataValidationError(
            "Duplicate chunk IDs detected."
        )

    # Validate filing dates.
    data["filing_date"] = pd.to_datetime(
        data["filing_date"],
        format="%Y-%m-%d",
        errors="coerce"
    )

    if data["filing_date"].isna().any():
        raise DataValidationError(
            "Invalid filing dates detected."
        )

    # Validate positive integer fields.
    for column in ["chunk_number", "word_count"]:
        values = data[column].astype(str).str.strip()

        if not values.str.fullmatch(r"[1-9]\d*").all():
            raise DataValidationError(
                f"Invalid positive integer values in {column}"
            )

        data[column] = values.astype(int)

    # Validate recorded word counts.
    calculated_word_counts = (
        data["chunk_text"]
        .astype(str)
        .str.split()
        .str.len()
    )

    if not calculated_word_counts.eq(data["word_count"]).all():
        raise DataValidationError(
            "Recorded word counts do not match chunk text."
        )

    # Validate filing-level consistency.
    for filing_id, group in data.groupby("filing_id"):

        if group["company"].nunique() != 1:
            raise DataValidationError(
                f"Inconsistent company for filing {filing_id}"
            )

        if group["filing_date"].nunique() != 1:
            raise DataValidationError(
                f"Inconsistent filing date for {filing_id}"
            )

        numbers = sorted(group["chunk_number"].tolist())

        expected = list(range(1, len(group) + 1))

        if numbers != expected:
            raise DataValidationError(
                f"Invalid chunk sequence for filing {filing_id}"
            )

    return data


def load_chunks(path: str | Path) -> pd.DataFrame:
    """Load and validate a chunk dataset."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Chunk dataset not found: {path}"
        )

    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    return validate_chunks(df)


def summarize_chunks(df: pd.DataFrame) -> dict:
    """Return summary statistics for validated chunk data."""

    return {
        "total_chunks": len(df),
        "total_filings": df["filing_id"].nunique(),
        "total_companies": df["company"].nunique(),
        "total_words": int(df["word_count"].sum()),
        "minimum_chunk_words": int(df["word_count"].min()),
        "maximum_chunk_words": int(df["word_count"].max()),
        "chunks_below_50_words": int(
            (df["word_count"] < 50).sum()
        ),
        "chunks_above_220_words": int(
            (df["word_count"] > 220).sum()
        ),
    }