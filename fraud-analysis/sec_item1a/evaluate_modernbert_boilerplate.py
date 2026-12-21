"""Compare lexical and semantic scores on the SAME reviewed disclosure pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

from generate_modernbert_embeddings import load_embedding_bundle, text_hash

CATEGORIES = ["potential_boilerplate", "modified_disclosure", "potential_novel_disclosure"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="./sec_item1a_data")
    parser.add_argument("--review-file", default=None,
                        help="Workbook filename in the qa directory, or an absolute path.")
    parser.add_argument("--reference-type", choices=["ai_assisted", "human"], default="ai_assisted")
    args = parser.parse_args()
    root = Path(args.output_dir)
    folder = root / "modernbert"
    out = root / "evaluation" / "modernbert_boilerplate" / args.reference_type
    out.mkdir(parents=True, exist_ok=True)
    default_review = ("boilerplate_AI_assisted_review.xlsx" if args.reference_type == "ai_assisted"
                      else "boilerplate_manual_review.xlsx")
    path = root / "qa" / (args.review_file or default_review)
    chunks, vectors, config = load_embedding_bundle(root)
    lookup = {cid: i for i, cid in enumerate(chunks["chunk_id"])}

    review = pd.read_excel(path, sheet_name="Review", dtype=str, keep_default_na=False)
    predictions = pd.read_excel(path, sheet_name="Model_Predictions", dtype=str, keep_default_na=False)
    # The workbook's historical match ID is in the hidden prediction sheet.
    review["manual_category"] = review["manual_category"].str.strip().str.lower()
    if not review["manual_category"].isin(CATEGORIES + ["", "uncertain"]).all():
        raise ValueError("Unexpected reference label(s).")
    if args.reference_type == "human" and review["review_notes"].str.contains(
            "AI-assisted:", case=False, regex=False).any():
        raise ValueError("AI-assisted annotations must not be reported as independent human labels.")
    if review["review_id"].duplicated().any() or predictions["review_id"].duplicated().any():
        raise ValueError("Duplicate review IDs.")
    pairs = review.merge(predictions[["review_id", "chunk_id", "matched_chunk_id",
                                       "max_similarity", "boilerplate_category"]],
                         on=["review_id", "chunk_id"], how="outer",
                         validate="one_to_one", indicator=True)
    if not pairs["_merge"].eq("both").all():
        raise ValueError("Review records and lexical prediction records do not align.")
    pairs = pairs.drop(columns="_merge").rename(
        columns={"max_similarity": "tfidf_similarity", "boilerplate_category": "tfidf_category"})
    pairs["tfidf_similarity"] = pd.to_numeric(pairs["tfidf_similarity"], errors="raise")
    if not pairs["tfidf_similarity"].between(0, 1).all():
        raise ValueError("Unexpected TF-IDF similarity range.")
    if not pairs["tfidf_category"].isin(CATEGORIES).all():
        raise ValueError("Unexpected TF-IDF category.")
    semantic = []

    for record in pairs.to_dict("records"):
        current_id, prior_id = record["chunk_id"], record["matched_chunk_id"]
        if current_id not in lookup or prior_id not in lookup:
            raise ValueError(f"Missing chunk ID for {record['review_id']}; use the original chunk CSV.")
        a, b = lookup[current_id], lookup[prior_id]
        current, prior = chunks.iloc[a], chunks.iloc[b]
        if (current["company"] != prior["company"]
                or current["company"] != record["company"]
                or current["filing_date"] <= prior["filing_date"]):
            raise ValueError(f"Invalid historical relationship: {record['review_id']}")
        if (current["filing_date"] != pd.Timestamp(record["filing_date"]).strftime("%Y-%m-%d")
                or prior["filing_date"] != pd.Timestamp(record["reference_filing_date"]).strftime("%Y-%m-%d")):
            raise ValueError(f"Review dates differ from corpus: {record['review_id']}")
        if (text_hash(record["chunk_text"]) != current["text_sha256"]
                or text_hash(record["matched_chunk_text"]) != prior["text_sha256"]):
            raise ValueError(f"Review text differs from embedding source: {record['review_id']}")
        semantic.append(float(np.clip(vectors[a] @ vectors[b], -1, 1)))

    pairs["modernbert_similarity"] = semantic
    pairs["modernbert_dissimilarity"] = 1 - pairs["modernbert_similarity"]
    pairs["evaluation_status"] = np.where(
        pairs["manual_category"].eq(""), "missing",
        np.where(pairs["manual_category"].eq("uncertain"), "uncertain", "included")
    )
    pairs.to_csv(out / "fixed_pair_scores.csv", index=False)
    evaluated = pairs.loc[pairs["evaluation_status"].eq("included")].copy()
    if evaluated.empty:
        raise ValueError("No evaluable labels found.")

    # Threshold-free binary discrimination, not a 3-class classifier.
    metrics = []
    for target, direction in [("potential_boilerplate", 1), ("potential_novel_disclosure", -1)]:
        truth = evaluated["manual_category"].eq(target).astype(int)
        for method, column in [("TF-IDF", "tfidf_similarity"), ("ModernBERT", "modernbert_similarity")]:
            scores = direction * evaluated[column]
            both = truth.nunique() == 2
            metrics.append({
                "task": target + "_vs_rest",
                "method": method,
                "reference_type": args.reference_type,
                "samples": len(truth),
                "positive_support": int(truth.sum()),
                "negative_support": int((1 - truth).sum()),
                "positive_prevalence": float(truth.mean()),
                "roc_auc": roc_auc_score(truth, scores) if both else np.nan,
                "average_precision": average_precision_score(truth, scores) if both else np.nan
            })
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out / "ranking_metrics.csv", index=False)
    stats = (evaluated.groupby("manual_category")[["tfidf_similarity", "modernbert_similarity"]]
             .agg(["count", "mean", "median", "std", "min", "max"]))
    stats.columns = ["_".join(c) for c in stats.columns]
    stats.to_csv(out / "category_similarity_summary.csv")
    evaluated.to_csv(out / "evaluated_fixed_pairs.csv", index=False)
    pairs.loc[~pairs["evaluation_status"].eq("included")].to_csv(out / "excluded_pairs.csv", index=False)

    labels = ["Boilerplate", "Modified", "Novel"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    positions = [i + 1 for i, category in enumerate(CATEGORIES)
                 if evaluated["manual_category"].eq(category).any()]
    for ax, col, title in zip(axes, ["tfidf_similarity", "modernbert_similarity"], ["TF-IDF", "ModernBERT"]):
        groups = [evaluated.loc[evaluated["manual_category"].eq(CATEGORIES[i - 1]), col].to_numpy()
                  for i in positions]
        ax.boxplot(groups, positions=positions)
        ax.set_xticks([1, 2, 3], labels, rotation=20)
        ax.set_xlim(0.5, 3.5)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(title)
        ax.set_ylabel("Cosine similarity")
    fig.suptitle("Fixed-pair similarity by reference category (" + args.reference_type + ")")
    fig.tight_layout()
    fig.savefig(out / "similarity_by_category.png", dpi=200)
    plt.close(fig)

    # Different retrieved pairs need new labels; never reuse the old labels.
    retrieval_config = json.loads((folder / "retrieval_config.json").read_text(encoding="utf-8"))
    if retrieval_config["embedding_file_sha256"] != config["embeddings_sha256"]:
        raise ValueError("Retrieval used a different embedding file; rerun detection.")
    retrieval = pd.read_csv(folder / "item1a_pilot_boilerplate_modernbert.csv",
                            dtype=str, keep_default_na=False)
    comparison = pairs[["review_id", "chunk_id", "matched_chunk_id"]].rename(
        columns={"matched_chunk_id": "tfidf_matched_chunk_id"})
    comparison = comparison.merge(
        retrieval[["chunk_id", "company", "filing_date", "reference_filing_date",
                   "chunk_text", "matched_chunk_id", "matched_chunk_text", "retrieval_status"]],
        on="chunk_id", how="left", validate="many_to_one", indicator=True)
    if not comparison["_merge"].eq("both").all() or not comparison["retrieval_status"].eq("scored").all():
        raise ValueError("Semantic retrieval missing for one or more reviewed chunks.")
    comparison = comparison.drop(columns="_merge")
    comparison["same_retrieved_chunk"] = comparison["tfidf_matched_chunk_id"].eq(comparison["matched_chunk_id"])
    comparison.to_csv(out / "retrieval_match_comparison.csv", index=False)
    changed = comparison.loc[~comparison["same_retrieved_chunk"]].copy()
    changed = changed[["review_id", "company", "filing_date", "reference_filing_date",
                       "chunk_id", "matched_chunk_id", "chunk_text", "matched_chunk_text"]]
    for col in ["manual_category", "match_relevance", "review_confidence", "review_notes"]:
        changed[col] = ""
    changed.to_csv(out / "new_semantic_pairs_for_review.csv", index=False)

    run = {
        "reference_type": args.reference_type,
        "reference_workbook": path.name,
        "embedding_file_sha256": config["embeddings_sha256"],
        "total_review_pairs": len(pairs),
        "evaluable_pairs": len(evaluated),
        "uncertain_pairs": int(pairs["evaluation_status"].eq("uncertain").sum()),
        "missing_pairs": int(pairs["evaluation_status"].eq("missing").sum()),
        "same_retrieved_chunks": int(comparison["same_retrieved_chunk"].sum()),
        "different_retrieved_chunks": len(changed),
        "thresholds": None,
        "reference_limitations": "Pairs selected using TF-IDF retrieval; labels are conditional on those matches. "
                                 "AI-assisted labels are not independent human ground truth. Small class sizes "
                                 "and selected sample limit generalisation. Novelty is not fraud evidence."
    }
    (out / "evaluation_config.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print("=" * 65)
    print("FYNTRA - FIXED-PAIR MODERNBERT COMPARISON")
    print("Reference:", args.reference_type)
    print("All pairs:", len(pairs), "| Included:", len(evaluated))
    print("Uncertain:", run["uncertain_pairs"], "| Missing:", run["missing_pairs"])
    print("\nThreshold-free ranking metrics:")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSimilarity by category:")
    print(stats.round(4).to_string())
    print("\nSame retrieved historical chunk:", run["same_retrieved_chunks"])
    print("Different matches requiring new review:", len(changed))
    print("Results saved:", out)


if __name__ == "__main__":
    main()
