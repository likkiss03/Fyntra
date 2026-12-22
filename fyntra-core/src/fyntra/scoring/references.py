"""Temporal reference selection for Fyntra."""

import pandas as pd

from fyntra.contracts import DataValidationError


def build_filing_index(
    chunks: pd.DataFrame,
    metadata: pd.DataFrame
) -> pd.DataFrame:
    """
    Build a filing-level index using validated chunks
    and SEC filing metadata.
    """

    required = {
        "filing_id",
        "cik",
        "filing_date"
    }

    missing = required - set(metadata.columns)

    if missing:
        raise DataValidationError(
            f"Missing metadata columns: {sorted(missing)}"
        )

    filing_index = chunks[
        ["filing_id", "company", "filing_date"]
    ].drop_duplicates().copy()

    if filing_index["filing_id"].duplicated().any():
        raise DataValidationError(
            "Inconsistent filing-level information."
        )

    source = metadata[
        ["filing_id", "cik", "filing_date"]
    ].copy()

    if source["filing_id"].duplicated().any():
        raise DataValidationError(
            "Duplicate filing IDs in SEC metadata."
        )

    source["cik"] = (
        source["cik"]
        .astype(str)
        .str.strip()
    )

    valid_cik = source["cik"].str.fullmatch(
        r"\d{1,10}"
    ).fillna(False)

    if not valid_cik.all():
        raise DataValidationError(
            "Invalid CIK values in metadata."
        )

    source["cik"] = source["cik"].str.zfill(10)

    source["filing_date"] = pd.to_datetime(
        source["filing_date"],
        errors="coerce"
    )

    source = source.rename(
        columns={"filing_date": "metadata_date"}
    )

    merged = filing_index.merge(
        source,
        on="filing_id",
        how="left",
        validate="one_to_one"
    )

    if merged["cik"].isna().any():
        raise DataValidationError(
            "SEC metadata missing for one or more filings."
        )

    if merged["metadata_date"].isna().any():
        raise DataValidationError(
            "Missing or invalid metadata filing dates."
        )

    if not merged["filing_date"].eq(
        merged["metadata_date"]
    ).all():
        raise DataValidationError(
            "Filing dates inconsistent with SEC metadata."
        )

    return merged[
        ["filing_id", "company", "cik", "filing_date"]
    ].sort_values(
        ["cik", "filing_date", "filing_id"]
    ).reset_index(drop=True)


def select_history_reference(
    filing_index: pd.DataFrame,
    target_filing_id: str
):
    """
    Return the latest strictly earlier filing
    belonging to the same SEC company.
    """

    target_rows = filing_index.loc[
        filing_index["filing_id"] == target_filing_id
    ]

    if len(target_rows) != 1:
        raise DataValidationError(
            f"Target filing is missing or non-unique: "
            f"{target_filing_id}"
        )

    target = target_rows.iloc[0]

    eligible = filing_index.loc[
        (filing_index["cik"] == target["cik"])
        &
        (
            filing_index["filing_date"]
            < target["filing_date"]
        )
        &
        (
            filing_index["filing_id"]
            != target_filing_id
        )
    ]

    if eligible.empty:
        return None

    # Filing ID provides deterministic tie-breaking
    # if multiple historical filings share a date.
    reference = eligible.sort_values(
        ["filing_date", "filing_id"],
        ascending=[False, True]
    ).iloc[0]

    return reference


def build_history_pairs(
    filing_index: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate an auditable historical reference table.
    """

    records = []

    for _, target in filing_index.iterrows():

        reference = select_history_reference(
            filing_index,
            target["filing_id"]
        )

        records.append({
            "filing_id": target["filing_id"],
            "company": target["company"],
            "cik": target["cik"],
            "filing_date": target["filing_date"],

            "reference_filing_id": (
                reference["filing_id"]
                if reference is not None
                else None
            ),

            "reference_filing_date": (
                reference["filing_date"]
                if reference is not None
                else None
            ),

            "history_status": (
                "available"
                if reference is not None
                else "no_history"
            )
        })

    return pd.DataFrame(records)