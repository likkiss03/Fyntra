"""Boilerplate-aware company-history anomaly scoring."""

import numpy as np
import pandas as pd

from fyntra.contracts import DataValidationError

from fyntra.scoring.references import build_history_pairs

from fyntra.scoring.similarity import (
    nearest_reference_matches
)

from fyntra.boilerplate.weights import (
    MODES,
    calculate_weights,
    weighted_anomaly_score
)


def score_company_history(
    chunks,
    embeddings,
    filing_index,
    strength=0.5
):
    """
    Score each filing against its latest eligible
    historical filing using BP0, BP1 and BP2.

    Embedding rows must have been aligned with chunks
    by the validated embedding bundle loader.
    """

    chunks = chunks.reset_index(drop=True)

    embeddings = np.asarray(embeddings)

    if embeddings.ndim != 2 or len(embeddings) != len(chunks):
        raise DataValidationError(
            "Chunk and embedding alignment mismatch."
        )

    if chunks["chunk_id"].duplicated().any():
        raise DataValidationError(
            "Duplicate chunk IDs."
        )

    if not 0 <= strength <= 1:
        raise ValueError(
            "Weighting strength must be between 0 and 1."
        )

    pairs = build_history_pairs(filing_index)

    if pairs["filing_id"].duplicated().any():
        raise DataValidationError(
            "Duplicate filing references."
        )

    if set(chunks["filing_id"]) != set(pairs["filing_id"]):
        raise DataValidationError(
            "Filing index does not match the embedding corpus."
        )

    groups = chunks.groupby(
        "filing_id",
        sort=False
    ).indices

    filing_results = []
    passage_results = []

    for pair in pairs.to_dict("records"):

        filing_id = pair["filing_id"]

        reference_id = pair["reference_filing_id"]

        target_positions = groups[filing_id]

        target_chunks = chunks.iloc[
            target_positions
        ].reset_index(drop=True)

        evidence = target_chunks[
            ["filing_id", "chunk_id"]
        ].copy()

        evidence["reference_filing_id"] = reference_id

        evidence["history_status"] = pair["history_status"]

        base_result = {
            "filing_id": filing_id,
            "company": pair["company"],
            "cik": pair["cik"],
            "filing_date": pair["filing_date"],
            "reference_filing_id": reference_id,
            "reference_filing_date": (
                pair["reference_filing_date"]
            ),
            "chunk_count": len(target_chunks)
        }

        # Handle earliest filings without history.
        if pd.isna(reference_id):

            evidence["matched_reference_chunk_id"] = None
            evidence["similarity"] = np.nan
            evidence["semantic_deviation"] = np.nan
            evidence["exact_repeat"] = pd.NA

            for mode in MODES:

                evidence[f"weight_{mode}"] = np.nan

                evidence[f"contribution_{mode}"] = np.nan

                filing_results.append({
                    **base_result,
                    "configuration": mode,
                    "historical_score": np.nan,
                    "exact_repeat_chunks": np.nan,
                    "status": "no_history"
                })

            passage_results.append(evidence)

            continue

        # Retrieve historical vectors.
        reference_positions = groups[reference_id]

        reference_chunks = chunks.iloc[
            reference_positions
        ].reset_index(drop=True)

        similarities, deviations, matched_indices = (
            nearest_reference_matches(
                embeddings[target_positions],
                embeddings[reference_positions]
            )
        )

        # Exact repetition may occur anywhere within
        # the eligible historical reference filing.
        exact_repeats = np.isin(
            target_chunks["text_sha256"],
            reference_chunks["text_sha256"]
        )

        evidence["matched_reference_chunk_id"] = (
            reference_chunks.iloc[
                matched_indices
            ]["chunk_id"].to_numpy()
        )

        evidence["similarity"] = similarities

        evidence["semantic_deviation"] = deviations

        evidence["exact_repeat"] = exact_repeats

        # Evaluate all three configurations using
        # identical targets, vectors and references.
        for mode in MODES:

            weights = calculate_weights(
                similarities,
                exact_repeats,
                mode=mode,
                strength=strength
            )

            score = weighted_anomaly_score(
                deviations,
                weights
            )

            evidence[f"weight_{mode}"] = weights

            total_weight = weights.sum()

            if total_weight > 0:

                evidence[f"contribution_{mode}"] = (
                    weights * deviations / total_weight
                )

            else:

                evidence[f"contribution_{mode}"] = np.nan

            filing_results.append({
                **base_result,
                "configuration": mode,
                "historical_score": score,
                "exact_repeat_chunks": int(
                    exact_repeats.sum()
                ),
                "status": (
                    "scored"
                    if np.isfinite(score)
                    else "zero_weight"
                )
            })

        passage_results.append(evidence)

    return (
        pd.DataFrame(filing_results),
        pd.concat(
            passage_results,
            ignore_index=True
        )
    )