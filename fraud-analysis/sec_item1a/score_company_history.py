"""Fyntra pilot: strictly historical disclosure deviation with BP0/BP1/BP2.

This script reuses frozen ModernBERT embeddings and the existing nearest-match
retrieval. It is descriptive, not a calibrated fraud or misstatement classifier.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from generate_modernbert_embeddings import load_embedding_bundle, file_hash, text_hash


MODES = ["BP0", "BP1", "BP2"]
MODES_DESCRIPTION = {
    "BP0": "No boilerplate treatment: weight = 1",
    "BP1": "Exact repeats: weight = 1 - lambda * exact_repeat",
    "BP2": "Semantic commonality: weight = 1 - lambda * clip(max_similarity, 0, 1)",
}


def score_history(root, strength, top_k):
    chunks, vectors, embedding_config = load_embedding_bundle(root)
    folder = root / "modernbert"
    retrieval_file = folder / "item1a_pilot_boilerplate_modernbert.csv"
    retrieval_config = json.loads((folder / "retrieval_config.json").read_text(encoding="utf-8"))
    if retrieval_config["embedding_file_sha256"] != embedding_config["embeddings_sha256"]:
        raise ValueError("Retrieval and embedding versions differ. Rerun ModernBERT detection.")
    retrieved = pd.read_csv(retrieval_file, dtype=str, keep_default_na=False)
    cols = [
        "chunk_id", "company", "filing_id", "filing_date", "text_sha256", "chunk_text",
        "reference_filing_id", "reference_filing_date", "matched_chunk_id", "matched_chunk_text",
        "max_semantic_similarity", "semantic_novelty_score", "retrieval_status",
    ]
    if not set(cols).issubset(retrieved.columns):
        raise ValueError(f"Missing retrieval fields: {set(cols) - set(retrieved.columns)}")
    if retrieved["chunk_id"].duplicated().any() or set(retrieved["chunk_id"]) != set(chunks["chunk_id"]):
        raise ValueError("Retrieval output does not cover each corpus chunk exactly once.")
    retrieved = retrieved.set_index("chunk_id")
    rows = []

    # Filing dates, not fiscal year labels, determine reference eligibility.
    for company, group in chunks.groupby("company", sort=True):
        filings = group[["filing_id", "filing_date"]].drop_duplicates().sort_values("filing_date")
        if filings["filing_date"].duplicated().any():
            raise ValueError(f"Multiple filings on the same date for {company}. Resolve before scoring.")
        previous = None
        for filing in filings.itertuples(index=False):
            current = group[group["filing_id"].eq(filing.filing_id)].sort_values("chunk_id")
            if previous is not None:
                if previous["filing_date"].iloc[0] >= filing.filing_date:
                    raise ValueError("Temporal leakage: prior filing is not strictly earlier.")
                prior_by_id = previous.set_index("chunk_id")
                # First matching ID gives deterministic exact-match evidence.
                prior_hashes = previous.drop_duplicates("text_sha256").set_index("text_sha256")["chunk_id"]
                matrix = np.clip(vectors[current.index.to_numpy()] @
                                 vectors[previous.index.to_numpy()].T, -1.0, 1.0)

            for pos, (_, chunk) in enumerate(current.iterrows()):
                record = retrieved.loc[chunk["chunk_id"]]
                for field in ["company", "filing_id", "filing_date", "text_sha256"]:
                    if str(record[field]) != str(chunk[field]):
                        raise ValueError(f"Retrieval/corpus mismatch: {chunk['chunk_id']} ({field})")
                if text_hash(record["chunk_text"]) != chunk["text_sha256"]:
                    raise ValueError("Retrieval current text does not match the original chunk.")
                base = {
                    "company": company, "filing_id": filing.filing_id, "filing_date": filing.filing_date,
                    "chunk_id": chunk["chunk_id"], "chunk_text": chunk["chunk_text"],
                    "text_sha256": chunk["text_sha256"],
                }
                if previous is None:
                    if record["retrieval_status"] != "no_history" or any(
                        record[field] != "" for field in ["matched_chunk_id", "reference_filing_id",
                                      "reference_filing_date", "max_semantic_similarity"]
                    ):
                        raise ValueError("Unexpected reference or score for a first filing.")
                    rows.append({**base, "status": "no_history", "reference_filing_id": "",
                                 "reference_filing_date": "", "matched_chunk_id": "",
                                 "matched_chunk_text": "", "exact_matched_chunk_id": "",
                                 "historical_similarity": np.nan, "historical_deviation": np.nan,
                                 "exact_repeat": np.nan, "semantic_commonality": np.nan,
                                 **{f"weight_{m}": np.nan for m in MODES}})
                    continue

                if (record["retrieval_status"] != "scored"
                    or record["reference_filing_id"] != previous["filing_id"].iloc[0]
                    or record["reference_filing_date"] != previous["filing_date"].iloc[0]
                    or record["matched_chunk_id"] not in prior_by_id.index):
                    raise ValueError(f"Invalid or non-eligible reference: {chunk['chunk_id']}")
                match = prior_by_id.loc[record["matched_chunk_id"]]
                if text_hash(record["matched_chunk_text"]) != match["text_sha256"]:
                    raise ValueError("Matched text differs from original historical chunk.")
                similarity = float(record["max_semantic_similarity"])
                novelty = float(record["semantic_novelty_score"])
                selected = previous["chunk_id"].tolist().index(record["matched_chunk_id"])
                if (not np.isfinite(similarity) or not -1.0 <= similarity <= 1.0
                    or not np.isclose(similarity, matrix[pos, selected], atol=1e-5, rtol=0)
                    or not np.isclose(similarity, matrix[pos].max(), atol=1e-5, rtol=0)
                    or not np.isclose(novelty, 1.0 - similarity, atol=1e-6, rtol=0)):
                    raise ValueError(f"Stored retrieval score is inconsistent with embeddings: {chunk['chunk_id']}")

                # Exact matching is independent of which semantic nearest
                # neighbour was retrieved; search the entire eligible filing.
                exact_id = prior_hashes.get(chunk["text_sha256"], "")
                exact = int(bool(exact_id))
                commonality = float(np.clip(similarity, 0.0, 1.0))
                rows.append({
                    **base, "status": "scored",
                    "reference_filing_id": match["filing_id"], "reference_filing_date": match["filing_date"],
                    "matched_chunk_id": match.name, "matched_chunk_text": match["chunk_text"],
                    "exact_matched_chunk_id": exact_id, "historical_similarity": similarity,
                    "historical_deviation": 1.0 - similarity, "exact_repeat": exact,
                    "semantic_commonality": commonality, "weight_BP0": 1.0,
                    "weight_BP1": 1.0 - strength * exact, "weight_BP2": 1.0 - strength * commonality,
                })
            print(f"{company} | {filing.filing_date} | {len(current)} chunks | "
                  f"{'no history' if previous is None else 'scored'}")
            previous = current

    scores = pd.DataFrame(rows)
    if scores["chunk_id"].duplicated().any() or set(scores["chunk_id"]) != set(chunks["chunk_id"]):
        raise ValueError("Chunk coverage failed.")
    scored = scores["status"].eq("scored")
    if not scores.loc[scored, "reference_filing_date"].lt(scores.loc[scored, "filing_date"]).all():
        raise ValueError("Temporal check failed.")
    if scored.any() and not all(scores.loc[scored, f"weight_{m}"].between(0, 1).all() for m in MODES):
        raise ValueError("Invalid boilerplate weights.")

    summary_rows, evidence_rows, ranking_rows = [], [], []
    for (company, fid, date), part in scores.groupby(["company", "filing_id", "filing_date"], sort=True):
        eligible = part[part["status"].eq("scored")].copy()
        n = len(eligible)
        if n and n != len(part):
            raise ValueError("Mixed eligibility within one filing.")
        row = {
            "company": company, "filing_id": fid, "filing_date": date,
            "reference_filing_id": eligible["reference_filing_id"].iloc[0] if n else "",
            "reference_filing_date": eligible["reference_filing_date"].iloc[0] if n else "",
            "total_chunks": len(part), "scored_chunks": n,
            "coverage": n / len(part),
            "exact_repeat_ratio": float(eligible["exact_repeat"].mean()) if n else np.nan,
            "mean_semantic_commonality": float(eligible["semantic_commonality"].mean()) if n else np.nan,
            "max_historical_deviation": float(eligible["historical_deviation"].max()) if n else np.nan,
        }
        for mode in MODES:
            denom = float(eligible[f"weight_{mode}"].sum())
            status = "no_history" if not n else "insufficient_weight" if denom <= 0 else "scored"
            value = float((eligible[f"weight_{mode}"] * eligible["historical_deviation"]).sum() / denom) \
                if status == "scored" else np.nan
            row[f"{mode}_historical_score"] = value
            row[f"{mode}_total_weight"] = denom if n else np.nan
            row[f"{mode}_status"] = status
            ranking_rows.append({"company": company, "filing_id": fid, "filing_date": date,
                                 "configuration": mode, "historical_score": value, "status": status})
            if status == "scored":
                # Per-chunk contributions sum to the filing-level weighted mean.
                weighted = eligible.copy()
                weighted["score_contribution"] = weighted[f"weight_{mode}"] * weighted["historical_deviation"] / denom
                if not np.isclose(weighted["score_contribution"].sum(), value):
                    raise ValueError("Contribution does not reconcile to filing score.")
                ranked = weighted.sort_values(["score_contribution", "chunk_id"], ascending=[False, True])
                for position, (_, e) in enumerate(ranked.head(top_k).iterrows(), 1):
                    evidence_rows.append({
                        "company": company, "filing_id": fid, "filing_date": date,
                        "configuration": mode, "evidence_rank": position, "chunk_id": e["chunk_id"],
                        "chunk_text": e["chunk_text"], "reference_filing_id": e["reference_filing_id"],
                        "reference_filing_date": e["reference_filing_date"],
                        "matched_chunk_id": e["matched_chunk_id"], "matched_chunk_text": e["matched_chunk_text"],
                        "exact_matched_chunk_id": e["exact_matched_chunk_id"], "exact_repeat": e["exact_repeat"],
                        "historical_similarity": e["historical_similarity"],
                        "historical_deviation": e["historical_deviation"],
                        "boilerplate_weight": e[f"weight_{mode}"],
                        "score_contribution": e["score_contribution"],
                    })
        summary_rows.append(row)

    filing_scores = pd.DataFrame(summary_rows)
    rankings = pd.DataFrame(ranking_rows)
    # These are retrospective pilot rankings, not an as-of-date alert threshold.
    rankings["pilot_rank"] = rankings.groupby("configuration")["historical_score"].rank(
        ascending=False, method="min", na_option="keep").astype("Int64")
    rankings = rankings.sort_values(["configuration", "pilot_rank", "filing_id"], na_position="last")
    return scores, filing_scores, rankings, pd.DataFrame(evidence_rows), embedding_config, retrieval_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="./sec_item1a_data")
    parser.add_argument("--lambda", dest="strength", type=float, default=0.5,
                        help="Provisional down-weighting strength, between 0 and 1 inclusive.")
    parser.add_argument("--top-k", type=int, default=5, help="Evidence chunks per filing/configuration.")
    args = parser.parse_args()
    if not math.isfinite(args.strength) or not 0 <= args.strength <= 1 or args.top_k < 1:
        parser.error("Use 0 <= lambda <= 1 and positive top-k.")
    root = Path(args.output_dir)
    out = root / "company_history"
    out.mkdir(parents=True, exist_ok=True)
    scores, filings, rankings, evidence, cfg, retrieval_file = score_history(root, args.strength, args.top_k)
    scores.to_csv(out / "historical_chunk_scores.csv", index=False)
    filings.to_csv(out / "historical_filing_scores.csv", index=False)
    rankings.to_csv(out / "historical_rankings.csv", index=False)
    evidence.to_csv(out / "top_historical_evidence.csv", index=False)
    counts = {m: int(filings[f"{m}_historical_score"].notna().sum()) for m in MODES}
    report = {
        "experiment": "Company-history pilot (G1/G2)",
        "reference_policy": "Immediately preceding available filing of the same company; strictly earlier filing date",
        "embedding_sha256": cfg["embeddings_sha256"],
        "retrieval_sha256": file_hash(retrieval_file),
        "distance": "1 - maximum historical ModernBERT cosine similarity",
        "aggregation": "sum(weight * chunk_distance) / sum(weight), equal chunk units",
        "exact_matching": "SHA256 after whitespace normalisation, case preserved; all chunks of prior filing",
        "semantic_commonality": "clip(maximum historical cosine similarity, 0, 1); not calibrated boilerplate probability",
        "configurations": MODES_DESCRIPTION,
        "lambda": args.strength,
        "lambda_status": "Provisional pilot assumption, not selected using evaluation labels",
        "top_k": args.top_k,
        "labels_used": False,
        "chunks": len(scores),
        "chunks_scored": int(scores["status"].eq("scored").sum()),
        "chunks_without_history": int(scores["status"].eq("no_history").sum()),
        "filings": len(filings),
        "filings_scored_by_configuration": counts,
        "limitations": [
            "Only immediately preceding filing used; later compare broader historical windows.",
            "Semantic commonality and deviation derive from the same similarity; BP2 preferentially weights less similar passages by construction.",
            "Raw ModernBERT similarities are compressed in this pilot; BP2 may show little change.",
            "Exact chunk matches are sensitive to segmentation and do not identify every repeated passage.",
            "Retrospective rankings are descriptive; no fraud labels, thresholds or detection accuracy.",
            "Original text preserved; boilerplate weights are reversible.",
        ],
    }
    (out / "experiment_config.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nFYNTRA - COMPANY HISTORY SCORING")
    print("Chunks:", len(scores))
    print("Scored chunks:", report["chunks_scored"])
    print("No history:", report["chunks_without_history"])
    print("Filings:", len(filings))
    print("Exact repeat chunks:", int(scores["exact_repeat"].sum()))
    print("Lambda:", args.strength)
    print("Scored filings by configuration:", counts)
    for mode in MODES:
        print(f"\n{mode} | Top 5 historical deviations:")
        top = rankings[(rankings["configuration"] == mode) & (rankings["status"] == "scored")].head(5)
        print(top[["pilot_rank", "company", "filing_date", "historical_score"]].to_string(
            index=False, float_format=lambda x: f"{x:.8f}"))
    print("\nSaved:", out)
    print("Historical deviation is not a fraud probability.")


if __name__ == "__main__":
    main()
