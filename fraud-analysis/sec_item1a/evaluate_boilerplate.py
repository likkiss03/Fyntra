"""Evaluate TF-IDF boilerplate predictions against reference annotations."""

import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    cohen_kappa_score,
    f1_score
)


CATEGORIES = [
    "potential_boilerplate",
    "modified_disclosure",
    "potential_novel_disclosure"
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        default="./sec_item1a_data"
    )

    parser.add_argument(
        "--review-file",
        default="boilerplate_AI_assisted_review.xlsx"
    )

    parser.add_argument(
        "--reference-type",
        choices=["ai_assisted", "human"],
        default="ai_assisted"
    )

    args = parser.parse_args()

    root = Path(args.output_dir)

    review_file = root / "qa" / args.review_file

    output_dir = (
        root
        / "evaluation"
        / "tfidf_boilerplate"
        / args.reference_type
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==========================================
    # LOAD REVIEW AND MODEL PREDICTIONS
    # ==========================================

    reviews = pd.read_excel(
        review_file,
        sheet_name="Review",
        engine="openpyxl"
    )

    predictions = pd.read_excel(
        review_file,
        sheet_name="Model_Predictions",
        engine="openpyxl"
    )

    reviews["manual_category"] = (
        reviews["manual_category"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    predictions["boilerplate_category"] = (
        predictions["boilerplate_category"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # ==========================================
    # VALIDATE AND MERGE
    # ==========================================

    data = reviews.merge(
        predictions,
        on=["review_id", "chunk_id"],
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not data["_merge"].eq("both").all():
        raise ValueError(
            "Review and prediction IDs do not match."
        )

    data = data.drop(columns=["_merge"])

    valid_reference = CATEGORIES + [
        "uncertain",
        ""
    ]

    if not data["manual_category"].isin(
        valid_reference
    ).all():
        raise ValueError("Invalid reference category.")

    if not data["boilerplate_category"].isin(
        CATEGORIES
    ).all():
        raise ValueError("Invalid prediction category.")

    # ==========================================
    # HANDLE UNCERTAIN / MISSING LABELS
    # ==========================================

    uncertain = data[
        data["manual_category"] == "uncertain"
    ].copy()

    missing = data[
        data["manual_category"] == ""
    ].copy()

    evaluated = data[
        data["manual_category"].isin(CATEGORIES)
    ].copy()

    if evaluated.empty:
        raise ValueError(
            "No valid reference annotations found."
        )

    y_true = evaluated["manual_category"]

    y_pred = evaluated["boilerplate_category"]

    evaluated["agreement"] = (
        y_true == y_pred
    )

    # ==========================================
    # EVALUATION METRICS
    # ==========================================

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=CATEGORIES,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=CATEGORIES,
        average="weighted",
        zero_division=0
    )

    kappa = cohen_kappa_score(
        y_true,
        y_pred
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CATEGORIES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        output_dir / "classification_report.csv"
    )

    # ==========================================
    # CONFUSION MATRIX
    # ==========================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CATEGORIES
    )

    cm_df = pd.DataFrame(
        cm,
        index=CATEGORIES,
        columns=CATEGORIES
    )

    cm_df.to_csv(
        output_dir / "confusion_matrix.csv"
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Boilerplate",
            "Modified",
            "Novel"
        ]
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"TF-IDF Boilerplate Evaluation\n"
        f"Reference: {args.reference_type}"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ==========================================
    # SAVE DISAGREEMENTS AND EXCLUDED SAMPLES
    # ==========================================

    disagreements = evaluated[
        ~evaluated["agreement"]
    ]

    evaluated.to_csv(
        output_dir / "evaluated_samples.csv",
        index=False
    )

    disagreements.to_csv(
        output_dir / "disagreements.csv",
        index=False
    )

    uncertain.to_csv(
        output_dir / "uncertain_samples.csv",
        index=False
    )

    missing.to_csv(
        output_dir / "missing_annotations.csv",
        index=False
    )

    # ==========================================
    # RESULTS CONFIGURATION
    # ==========================================

    metrics = {
        "method": "TF-IDF cosine similarity",
        "reference_type": args.reference_type,
        "reference_file": args.review_file,
        "total_samples": len(data),
        "evaluated_samples": len(evaluated),
        "uncertain_samples": len(uncertain),
        "missing_annotations": len(missing),
        "matching_predictions": int(
            evaluated["agreement"].sum()
        ),
        "disagreements": len(disagreements),
        "accuracy_against_reference": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cohen_kappa": (
            float(kappa)
            if pd.notna(kappa)
            else None
        ),
        "reference_limitation": (
            "AI-assisted labels are provisional "
            "and not independently verified ground truth."
            if args.reference_type == "ai_assisted"
            else
            "Human annotations; reviewer independence "
            "must be documented separately."
        )
    }

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False
    )

    with open(
        output_dir / "evaluation_config.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=4)

    # ==========================================
    # PRINT RESULTS
    # ==========================================

    print("=" * 65)
    print("FYNTRA - TF-IDF BOILERPLATE EVALUATION")
    print("=" * 65)

    print("Reference type:", args.reference_type)
    print("Total samples:", len(data))
    print("Evaluated samples:", len(evaluated))
    print("Uncertain samples:", len(uncertain))
    print("Missing annotations:", len(missing))

    print(f"\nAgreement: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Cohen's Kappa: {kappa:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=CATEGORIES,
            zero_division=0
        )
    )

    print("\nConfusion matrix:")
    print(cm_df.to_string())

    print("\nResults saved at:", output_dir)
    print("=" * 65)


if __name__ == "__main__":
    main()