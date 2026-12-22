"""Boilerplate-aware industry-peer anomaly scoring."""

import numpy as np
import pandas as pd

from fyntra.contracts import DataValidationError

from fyntra.scoring.peer_references import (
    prepare_industry_index,
    select_peer_references
)

from fyntra.scoring.similarity import (
    nearest_reference_matches
)

from fyntra.boilerplate.weights import (
    MODES,
    weighted_anomaly_score
)


def score_industry_peers(
    chunks,
    embeddings,
    filing_index,
    history_evidence,
    minimum_peers=2
):
    """
    Calculate industry-peer anomaly scores.

    Reuse historical boilerplate weights to isolate
    the impact of the industry-peer reference frame.
    """

    if minimum_peers < 1:
        raise ValueError(
            "Minimum peers must be positive."
        )

    chunks = chunks.reset_index(drop=True)

    embeddings = np.asarray(embeddings)

    filing_index = prepare_industry_index(
        filing_index
    )

    if embeddings.ndim != 2 or \
            len(embeddings) != len(chunks):

        raise DataValidationError(
            "Embedding alignment mismatch."
        )

    if chunks["chunk_id"].duplicated().any():
        raise DataValidationError(
            "Duplicate chunk IDs."
        )

    if set(chunks["filing_id"]) != set(
        filing_index["filing_id"]
    ):
        raise DataValidationError(
            "Industry index and chunk corpus differ."
        )

    required_history = {
        "chunk_id",
        "filing_id",
        "history_status",
        "weight_BP0",
        "weight_BP1",
        "weight_BP2"
    }

    if required_history - set(history_evidence.columns):
        raise DataValidationError(
            "Incomplete historical evidence."
        )

    if history_evidence["chunk_id"].duplicated().any():
        raise DataValidationError(
            "Duplicate historical evidence IDs."
        )

    if set(history_evidence["chunk_id"]) != set(
        chunks["chunk_id"]
    ):
        raise DataValidationError(
            "Historical evidence does not match chunks."
        )

    history_evidence = history_evidence.set_index(
        "chunk_id"
    )

    groups = chunks.groupby(
        "filing_id",
        sort=False
    ).indices

    filing_results = []
    passage_results = []
    reference_results = []

    for target in filing_index.to_dict("records"):

        filing_id = target["filing_id"]

        positions = groups[filing_id]

        target_chunks = chunks.iloc[
            positions
        ].reset_index(drop=True)

        peers = select_peer_references(
            filing_index,
            filing_id
        )

        peer_count = peers["cik"].nunique()

        for peer in peers.to_dict("records"):

            reference_results.append({
                "filing_id": filing_id,
                "target_filing_date": target["filing_date"],
                "peer_filing_id": peer["filing_id"],
                "peer_cik": peer["cik"],
                "peer_filing_date": peer["filing_date"],
                "sic": target["sic"]
            })

        evidence = target_chunks[
            ["filing_id", "chunk_id"]
        ].copy()

        base = {
            "filing_id": filing_id,
            "company": target["company"],
            "cik": target["cik"],
            "filing_date": target["filing_date"],
            "sic": target["sic"],
            "peer_count": peer_count
        }

        # Explicitly handle unavailable references.
        if not target["sic"] or peer_count < minimum_peers:

            status = (
                "missing_sic"
                if not target["sic"]
                else "insufficient_peers"
            )

            evidence["peer_status"] = status

            evidence["matched_peer_chunk_id"] = None

            evidence["matched_peer_filing_id"] = None

            evidence["peer_similarity"] = np.nan

            evidence["peer_deviation"] = np.nan

            for mode in MODES:

                evidence[f"peer_weight_{mode}"] = np.nan

                evidence[f"peer_contribution_{mode}"] = np.nan

                filing_results.append({
                    **base,
                    "configuration": mode,
                    "peer_score": np.nan,
                    "boilerplate_status": "not_applied",
                    "status": status
                })

            passage_results.append(evidence)

            continue

        # Combine chunks from eligible peer filings.
        reference_positions = np.concatenate([
            groups[peer_id]
            for peer_id in peers["filing_id"]
        ])

        reference_chunks = chunks.iloc[
            reference_positions
        ].reset_index(drop=True)

        similarities, deviations, matched_indices = (
            nearest_reference_matches(
                embeddings[positions],
                embeddings[reference_positions]
            )
        )

        matched_chunks = reference_chunks.iloc[
            matched_indices
        ]

        evidence["matched_peer_chunk_id"] = (
            matched_chunks["chunk_id"].to_numpy()
        )

        evidence["matched_peer_filing_id"] = (
            matched_chunks["filing_id"].to_numpy()
        )

        evidence["peer_similarity"] = similarities

        evidence["peer_deviation"] = deviations

        evidence["peer_status"] = "reference_available"

        historical = history_evidence.loc[
            target_chunks["chunk_id"].tolist()
        ]

        if not historical["filing_id"].eq(filing_id).all():
            raise DataValidationError(
                "Historical evidence filing mismatch."
            )

        history_states = historical[
            "history_status"
        ].unique()

        if len(history_states) != 1:
            raise DataValidationError(
                "Inconsistent historical evidence status."
            )

        history_state = history_states[0]

        if history_state not in {"available", "no_history"}:
            raise DataValidationError(
                "Unexpected historical evidence status."
            )

        has_history = history_state == "available"

        for mode in MODES:

            if has_history:

                weights = historical[
                    f"weight_{mode}"
                ].to_numpy(dtype=float)

                bp_status = "historical_weights"

            else:

                # Do not invent boilerplate scores when
                # a company's history is unavailable.
                weights = np.ones(len(target_chunks))

                bp_status = "unassessed_no_history"

            score = weighted_anomaly_score(
                deviations,
                weights
            )

            evidence[f"peer_weight_{mode}"] = weights

            total_weight = weights.sum()

            if total_weight > 0:

                evidence[f"peer_contribution_{mode}"] = (
                    weights * deviations / total_weight
                )

            else:

                evidence[f"peer_contribution_{mode}"] = np.nan

            filing_results.append({
                **base,
                "configuration": mode,
                "peer_score": score,
                "boilerplate_status": bp_status,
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
        ),
        pd.DataFrame(
            reference_results,
            columns=[
                "filing_id",
                "target_filing_date",
                "peer_filing_id",
                "peer_cik",
                "peer_filing_date",
                "sic"
            ]
        )
    )