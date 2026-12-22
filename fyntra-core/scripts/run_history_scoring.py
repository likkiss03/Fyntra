"""Run Fyntra company-history scoring."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from fyntra.representations.bundle import (
    load_embedding_bundle,
    file_hash
)

from fyntra.scoring.references import (
    build_filing_index
)

from fyntra.scoring.history import (
    score_company_history
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="./data/pilot"
    )

    parser.add_argument(
        "--metadata",
        required=True
    )

    parser.add_argument(
        "--config",
        default="./configs/model_config.yaml"
    )

    args = parser.parse_args()

    with open(
        args.config,
        encoding="utf-8"
    ) as file:

        model_config = yaml.safe_load(file)

    strength = float(
        model_config["boilerplate"]["lambda"]
    )

    chunks, embeddings, embedding_config = (
        load_embedding_bundle(args.data_dir)
    )

    metadata = pd.read_csv(
        args.metadata,
        dtype={
            "filing_id": str,
            "cik": str
        },
        keep_default_na=False
    )

    filing_index = build_filing_index(
        chunks,
        metadata
    )

    scores, passages = score_company_history(
        chunks,
        embeddings,
        filing_index,
        strength=strength
    )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_dir = (
        Path("runs") / "company_history" / run_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    scores.to_csv(
        output_dir / "filing_scores.csv",
        index=False
    )

    passages.to_csv(
        output_dir / "passage_evidence.csv",
        index=False
    )

    run_config = {
        "run_id": run_id,
        "model_config": model_config,
        "embedding_config": embedding_config,
        "filing_metadata_sha256": file_hash(args.metadata),
        "deviation_formula": "(1 - cosine_similarity) / 2",
        "configurations": ["BP0", "BP1", "BP2"]
    }

    with open(
        output_dir / "run_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            run_config,
            file,
            indent=4
        )

    print("=" * 65)
    print("FYNTRA - COMPANY HISTORY ANOMALY SCORING")
    print("=" * 65)

    print("Filings:", chunks["filing_id"].nunique())
    print("Chunks:", len(chunks))
    print("Lambda:", strength)

    print("\nScore coverage:")

    print(
        pd.crosstab(
            scores["configuration"],
            scores["status"]
        ).to_string()
    )

    for mode in ["BP0", "BP1", "BP2"]:

        top = scores.loc[
            (scores["configuration"] == mode)
            & (scores["status"] == "scored")
        ].sort_values(
            "historical_score",
            ascending=False
        ).head(5)

        print(f"\n{mode} - Top 5 historical deviations")

        print(
            top[
                [
                    "company",
                    "filing_date",
                    "historical_score"
                ]
            ].to_string(index=False)
        )

    print("\nPassage evidence rows:", len(passages))

    print("Results saved:", output_dir.resolve())

    print(
        "Historical deviation is not "
        "a fraud probability."
    )


if __name__ == "__main__":
    main()