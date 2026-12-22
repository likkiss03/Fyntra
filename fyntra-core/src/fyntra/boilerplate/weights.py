"""Reversible boilerplate weighting configurations."""

import numpy as np

from fyntra.contracts import DataValidationError


MODES = ("BP0", "BP1", "BP2")


def calculate_weights(
    similarities,
    exact_repeats,
    mode="BP0",
    strength=0.5
):
    """
    BP0: No weighting.
    BP1: Exact-repeat weighting.
    BP2: Semantic similarity weighting.
    """

    similarities = np.asarray(
        similarities,
        dtype=float
    )

    exact_repeats = np.asarray(
        exact_repeats,
        dtype=bool
    )

    if similarities.ndim != 1:
        raise DataValidationError(
            "Expected one-dimensional similarities."
        )

    if similarities.shape != exact_repeats.shape:
        raise DataValidationError(
            "Similarity and repeat arrays must align."
        )

    if not np.isfinite(similarities).all():
        raise DataValidationError(
            "Invalid similarity values."
        )

    if np.any(similarities < -1) or np.any(similarities > 1):
        raise DataValidationError(
            "Similarity values outside [-1, 1]."
        )

    if not 0 <= strength <= 1:
        raise ValueError(
            "Weighting strength must be between 0 and 1."
        )

    if mode == "BP0":

        weights = np.ones_like(similarities)

    elif mode == "BP1":

        weights = (
            1.0 - strength * exact_repeats
        )

    elif mode == "BP2":

        weights = (
            1.0
            - strength * np.clip(similarities, 0, 1)
        )

    else:

        raise ValueError(
            f"Unknown boilerplate mode: {mode}"
        )

    return weights


def weighted_anomaly_score(deviations, weights):
    """Calculate the weighted mean semantic deviation."""

    deviations = np.asarray(
        deviations,
        dtype=float
    )

    weights = np.asarray(
        weights,
        dtype=float
    )

    if deviations.ndim != 1 or \
            deviations.shape != weights.shape:

        raise DataValidationError(
            "Deviation and weight arrays must align."
        )

    if not np.isfinite(deviations).all() or \
            not np.isfinite(weights).all():

        raise DataValidationError(
            "Invalid deviations or weights."
        )

    if np.any(deviations < 0) or np.any(deviations > 1):
        raise DataValidationError(
            "Deviations outside [0, 1]."
        )

    if np.any(weights < 0) or np.any(weights > 1):
        raise DataValidationError(
            "Weights outside [0, 1]."
        )

    total_weight = weights.sum()

    if total_weight == 0:

        # No usable weighted evidence.
        return float("nan")

    return float(
        np.sum(weights * deviations)
        / total_weight
    )