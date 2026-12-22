"""Export readable Item 1A sections for peer dataset review."""

from pathlib import Path

import pandas as pd


DATASETS = [
    Path("sec_item1a_peer_data"),
    Path("sec_item1a_pnc_data")
]


for root in DATASETS:

    source = root / "item1a_pilot_candidates.csv"

    df = pd.read_csv(
        source,
        keep_default_na=False
    )

    output_dir = root / "qa" / "review_texts"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    exported = 0

    for _, row in df.iterrows():

        text = str(row["item1a_text"]).strip()

        if not text:
            continue

        filename = (
            f"{row['company']}_"
            f"{row['filing_date']}_"
            f"{row['filing_id']}.txt"
        )

        content = (
            f"Company: {row['company']}\n"
            f"Filing date: {row['filing_date']}\n"
            f"Filing ID: {row['filing_id']}\n"
            f"Source: {row['source_url']}\n"
            f"Words: {row['word_count']}\n"
            f"Status: {row['extraction_status']}\n"
            + "=" * 70
            + "\n\n"
            + text
        )

        (output_dir / filename).write_text(
            content,
            encoding="utf-8"
        )

        exported += 1

    print(f"{root}: {exported} review files exported")
    print("Saved:", output_dir.resolve())
    