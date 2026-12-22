"""Leakage-aware industry-peer reference selection."""

import pandas as pd

from fyntra.contracts import DataValidationError


def prepare_industry_index(filing_index):

    required = {
        "filing_id",
        "company",
        "cik",
        "filing_date",
        "sic"
    }

    missing = required - set(filing_index.columns)

    if missing:
        raise DataValidationError(
            f"Missing industry columns: {sorted(missing)}"
        )

    data = filing_index.copy()

    if data["filing_id"].duplicated().any():
        raise DataValidationError(
            "Duplicate filing IDs."
        )

    data["filing_date"] = pd.to_datetime(
        data["filing_date"],
        errors="coerce"
    )

    if data["filing_date"].isna().any():
        raise DataValidationError(
            "Invalid industry reference dates."
        )

    def normalize_sic(value):

        if pd.isna(value):
            return ""

        value = str(value).strip()

        if not value:
            return ""

        if not value.isdigit() or len(value) > 4:
            raise DataValidationError(
                f"Invalid SIC code: {value}"
            )

        value = value.zfill(4)

        # Unknown or nonclassifiable industries
        # cannot provide reliable peer references.
        if value in {"0000", "9999"}:
            return ""

        return value

    data["sic"] = data["sic"].map(normalize_sic)

    return data


def select_peer_references(
    filing_index,
    target_filing_id
):
    """
    Select the latest strictly earlier filing
    from each eligible same-industry company.
    """

    data = prepare_industry_index(filing_index)

    target_rows = data.loc[
        data["filing_id"] == target_filing_id
    ]

    if len(target_rows) != 1:
        raise DataValidationError(
            f"Invalid target filing: {target_filing_id}"
        )

    target = target_rows.iloc[0]

    if not target["sic"]:
        return data.iloc[0:0].copy()

    eligible = data.loc[
        (data["cik"] != target["cik"])
        &
        (
            data["filing_date"]
            < target["filing_date"]
        )
    ]

    # Keep the latest earlier filing per company.
    latest = eligible.sort_values(
        ["filing_date", "filing_id"],
        ascending=[False, True]
    ).drop_duplicates(
        subset=["cik"],
        keep="first"
    )

    # Check the industry classification of the
    # selected historical filing.
    peers = latest.loc[
        latest["sic"] == target["sic"]
    ]

    return peers.sort_values(
        ["cik", "filing_date", "filing_id"]
    ).reset_index(drop=True)