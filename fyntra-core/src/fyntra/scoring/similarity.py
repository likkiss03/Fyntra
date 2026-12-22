"""Semantic similarity and deviation calculations."""

import numpy as np

from fyntra.contracts import DataValidationError


def validate_vectors(vectors):

    vectors = np.asarray(vectors, dtype=np.float64)

    if vectors.ndim != 2 or vectors.shape[0] == 0 \
            or vectors.shape[1] == 0:

        raise DataValidationError(
            "Expected a non-empty embedding matrix."
        )

    if not np.isfinite(vectors).all():

        raise DataValidationError(
            "Non-finite embedding values."
        )

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(
        norms, 1.0, atol=1e-4, rtol=0
    ):
        raise DataValidationError(
            "Embeddings must be L2-normalized."
        )

    return vectors


def nearest_reference_matches(
    target_vectors,
    reference_vectors
):
    """
    Find the closest reference passage for each
    target passage using cosine similarity.
    """

    targets = validate_vectors(target_vectors)

    references = validate_vectors(reference_vectors)

    if targets.shape[1] != references.shape[1]:

        raise DataValidationError(
            "Embedding dimensions do not match."
        )

    similarity_matrix = np.clip(
        targets @ references.T,
        -1.0,
        1.0
    )

    matched_indices = np.argmax(
        similarity_matrix,
        axis=1
    )

    similarities = similarity_matrix[
        np.arange(len(targets)),
        matched_indices
    ]

    deviations = (1.0 - similarities) / 2.0

    return similarities, deviations, matched_indices
