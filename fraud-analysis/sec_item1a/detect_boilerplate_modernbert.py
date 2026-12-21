"""Retrieve prior same-company disclosures using frozen semantic embeddings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from generate_modernbert_embeddings import load_embedding_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="./sec_item1a_data")
    args = parser.parse_args()
    root = Path(args.output_dir)
    folder = root / "modernbert"
    chunks, vectors, config = load_embedding_bundle(root)

    # Data order is verified against the embedding matrix by the loader.
    rows = []
    for company, group in chunks.groupby("company", sort=True):
        filings = (group[["filing_id", "filing_date"]]
                   .drop_duplicates().sort_values("filing_date"))
        if filings["filing_date"].duplicated().any():
            raise ValueError(f"Ambiguous same-date filings for {company}; resolve before scoring.")
        previous = None
        print(f"Processing: {company}")

        for filing in filings.itertuples(index=False):
            current = group.loc[group["filing_id"].eq(filing.filing_id)].sort_values("chunk_id")
            indices = current.index.to_numpy()
            if previous is None:
                for row in current.to_dict("records"):
                    rows.append({
                        **row, "reference_filing_id": "", "reference_filing_date": "",
                        "matched_chunk_id": "", "matched_chunk_text": "",
                        "max_semantic_similarity": np.nan, "semantic_novelty_score": np.nan,
                        "retrieval_status": "no_history"
                    })
                print(f"  {filing.filing_date}: no history ({len(current)} chunks)")
            else:
                ref_indices = previous.index.to_numpy()
                assert previous["filing_date"].iloc[0] < filing.filing_date
                similarities = np.clip(vectors[indices] @ vectors[ref_indices].T, -1.0, 1.0)
                best = np.argmax(similarities, axis=1)
                for n, row in enumerate(current.to_dict("records")):
                    match = previous.iloc[best[n]]
                    similarity = float(similarities[n, best[n]])
                    rows.append({
                        **row,
                        "reference_filing_id": match["filing_id"],
                        "reference_filing_date": match["filing_date"],
                        "matched_chunk_id": match["chunk_id"],
                        "matched_chunk_text": match["chunk_text"],
                        "max_semantic_similarity": similarity,
                        "semantic_novelty_score": 1.0 - similarity,
                        "retrieval_status": "scored"
                    })
                print(f"  {filing.filing_date}: {len(current)} chunks compared against {len(previous)} historical chunks")
            previous = current

    scores = pd.DataFrame(rows)
    if scores["chunk_id"].duplicated().any() or set(scores["chunk_id"]) != set(chunks["chunk_id"]):
        raise ValueError("Retrieval output failed chunk coverage checks.")
    scored = scores["retrieval_status"].eq("scored")
    if not scores.loc[scored, "reference_filing_date"].lt(scores.loc[scored, "filing_date"]).all():
        raise ValueError("Temporal leakage detected.")
    if not scores.loc[scored, "max_semantic_similarity"].notna().all():
        raise ValueError("Missing semantic scores for historical matches.")
    summary = (
        scores.groupby(["company", "filing_id", "filing_date"], as_index=False)
        .agg(total_chunks=("chunk_id", "size"),
             scored_chunks=("max_semantic_similarity", "count"),
             mean_semantic_similarity=("max_semantic_similarity", "mean"),
             median_semantic_similarity=("max_semantic_similarity", "median"),
             mean_semantic_novelty=("semantic_novelty_score", "mean"))
    )
    summary["chunks_without_history"] = summary["total_chunks"] - summary["scored_chunks"]
    details_path = folder / "item1a_pilot_boilerplate_modernbert.csv"
    summary_path = folder / "item1a_pilot_modernbert_summary.csv"
    scores.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    run = {
        "method": "ModernBERT cosine similarity",
        "embedding_model": config["model_name"],
        "embedding_file_sha256": config["embeddings_sha256"],
        "reference_policy": "Immediately preceding filing of the same company, strictly earlier filing date",
        "tie_break": "First maximum after sorting prior chunks by chunk_id",
        "score_range": [-1, 1],
        "novelty_score_range": [0, 2],
        "classification_thresholds": None,
        "total_chunks": len(scores),
        "scored_chunks": int(scored.sum()),
        "chunks_without_history": int((~scored).sum()),
        "note": "Semantic novelty is a distance, not a fraud probability. No category thresholds have been calibrated."
    }
    (folder / "retrieval_config.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print("\nFYNTRA - MODERNBERT HISTORICAL RETRIEVAL")
    print("Total chunks:", len(scores))
    print("Scored chunks:", int(scored.sum()))
    print("Chunks without history:", int((~scored).sum()))
    print(scores["max_semantic_similarity"].describe().to_string())
    print("Details:", details_path)
    print("Summary:", summary_path)
    print("Continuous scores only; no unvalidated category thresholds applied.")


if __name__ == "__main__":
    main()
