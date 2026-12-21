"""Audit industry groups for the existing SEC pilot companies."""

import os
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from acquire import SecClient


root = Path("./sec_item1a_data")

metadata = pd.read_csv(
    root / "metadata" / "pilot_filing_metadata.csv",
    dtype={"cik": str}
)

companies = metadata[
    ["company", "cik"]
].drop_duplicates()

client = SecClient(
    os.environ.get("SEC_CONTACT_EMAIL")
)

records = []

for row in companies.itertuples(index=False):

    cik = str(row.cik).zfill(10)

    url = (
        f"https://data.sec.gov/submissions/"
        f"CIK{cik}.json"
    )

    print("Checking:", row.company)

    payload = client.get(url).json()

    records.append({
        "company": row.company,
        "cik": cik,
        "sic": str(payload.get("sic") or "unknown"),
        "sic_description": payload.get(
            "sicDescription", "unknown"
        ),
        "source_url": url,
        "retrieved_at": datetime.now(timezone.utc).isoformat()
    })

result = pd.DataFrame(records)

result["companies_in_same_sic"] = (
    result.groupby("sic")["cik"]
    .transform("nunique")
)

result["eligible_peer_companies"] = (
    result["companies_in_same_sic"] - 1
)

result.loc[
    result["sic"].eq("unknown"),
    "eligible_peer_companies"
] = 0

output = root / "metadata" / "peer_group_audit.csv"

result.to_csv(output, index=False)

print("\n=== INDUSTRY GROUP AUDIT ===")

print(
    result[
        [
            "company",
            "sic",
            "sic_description",
            "eligible_peer_companies"
        ]
    ].to_string(index=False)
)

print("\nSaved:", output)