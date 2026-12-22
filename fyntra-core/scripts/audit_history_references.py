"""Audit historical reference selection on real SEC filings."""

import argparse
from pathlib import Path

import pandas as pd

from fyntra.contracts import load_chunks

from fyntra.scoring.references import (
    build_filing_index,
    build_history_pairs
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", required=True)

    args = parser.parse_args()

    root = Path(args.data_dir)

    chunks = load_chunks(
        root / "item1a_pilot_chunks.csv"
    )

    metadata = pd.read_csv(
        root / "metadata" / "pilot_filing_metadata.csv",
        dtype={"cik": str, "filing_id": str},
        keep_default_na=False
    )

    filing_index = build_filing_index(
        chunks,
        metadata
    )

    pairs = build_history_pairs(filing_index)

    output_dir = Path("runs") / "reference_audit"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    filing_index.to_csv(
        output_dir / "filing_index.csv",
        index=False
    )

    pairs.to_csv(
        output_dir / "history_reference_pairs.csv",
        index=False
    )

    available = pairs.loc[
        pairs["history_status"] == "available"
    ]

    violations = (
        available["reference_filing_date"]
        >= available["filing_date"]
    ).sum()

    print("=" * 60)
    print("FYNTRA - TEMPORAL REFERENCE AUDIT")
    print("=" * 60)

    print("Total filings:", len(filing_index))
    print("Companies:", filing_index["cik"].nunique())

    print("\nReference coverage:")

    print(
        pairs["history_status"]
        .value_counts()
        .to_string()
    )

    print("\nTemporal leakage violations:", violations)

    print("\nCoverage by company:")

    print(
        pd.crosstab(
            pairs["company"],
            pairs["history_status"]
        ).to_string()
    )

    print("\nReference pairs:")

    print(
        pairs[
            [
                "company",
                "filing_date",
                "reference_filing_date",
                "history_status"
            ]
        ].to_string(index=False)
    )

    if violations:
        raise RuntimeError(
            "Temporal leakage detected."
        )

    print("\nSaved:", output_dir.resolve())
    print("Reference audit completed successfully.")


if __name__ == "__main__":
    main()