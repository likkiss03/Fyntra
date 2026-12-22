"""Loading and validation of frozen ModernBERT embeddings."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fyntra.contracts import (
    DataValidationError,
    load_chunks
)


def text_hash(text: str) -> str:
    """Generate a whitespace-insensitive text fingerprint."""

    normalized = " ".join(str(text).split())

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def file_hash(path: str | Path) -> str:
    """Generate a SHA-256 checksum for a file."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def load_embedding_bundle(root: str | Path):
    """
    Load and validate an existing ModernBERT embedding bundle.

    Returns
    -------
    chunks:
        Validated chunk metadata and original text.

    embeddings:
        L2-normalized embedding matrix.

    config:
        Recorded embedding-generation configuration.
    """

    root = Path(root)

    source_path = root / "item1a_pilot_chunks.csv"

    embedding_dir = root / "modernbert"

    vector_path = (
        embedding_dir / "modernbert_chunk_embeddings.npy"
    )

    metadata_path = (
        embedding_dir / "embedding_metadata.csv"
    )

    config_path = (
        embedding_dir / "experiment_config.json"
    )

    for path in [
        source_path,
        vector_path,
        metadata_path,
        config_path
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    # Validate source and embedding file integrity.
    if file_hash(source_path) != config["source_sha256"]:
        raise DataValidationError(
            "Source dataset checksum mismatch."
        )

    if file_hash(vector_path) != config["embeddings_sha256"]:
        raise DataValidationError(
            "Embedding file checksum mismatch."
        )

    if config["model_name"] != "answerdotai/ModernBERT-base":
        raise DataValidationError(
            "Unexpected embedding model."
        )

    if config["embedding_dimensions"] != 768:
        raise DataValidationError(
            "Unexpected configured embedding dimensions."
        )

    chunks = load_chunks(source_path)

    metadata = pd.read_csv(
        metadata_path,
        dtype=str,
        keep_default_na=False
    )

    embeddings = np.load(
        vector_path,
        allow_pickle=False
    )

    # Validate metadata columns.
    match_columns = [
        "chunk_id",
        "filing_id",
        "company",
        "filing_date",
        "text_sha256"
    ]

    missing = set(match_columns) - set(metadata.columns)

    if missing:
        raise DataValidationError(
            f"Missing embedding metadata: {sorted(missing)}"
        )

    if metadata["chunk_id"].duplicated().any():
        raise DataValidationError(
            "Duplicate embedding chunk IDs."
        )

    # Recalculate source text fingerprints.
    chunks["text_sha256"] = (
        chunks["chunk_text"].map(text_hash)
    )

    chunks["filing_date"] = (
        chunks["filing_date"].dt.strftime("%Y-%m-%d")
    )

    # Require original source order for this frozen bundle.
    source_identity = chunks[
        match_columns
    ].reset_index(drop=True)

    embedding_identity = metadata[
        match_columns
    ].reset_index(drop=True)

    if not source_identity.equals(embedding_identity):
        raise DataValidationError(
            "Embedding metadata does not match source "
            "chunk identities, text or row order."
        )

    # Validate matrix shape.
    expected_shape = (
        len(chunks),
        config["embedding_dimensions"]
    )

    if embeddings.shape != expected_shape:
        raise DataValidationError(
            f"Expected {expected_shape}, "
            f"received {embeddings.shape}"
        )

    if len(chunks) != config["chunk_count"]:
        raise DataValidationError(
            "Configured chunk count mismatch."
        )

    if not np.issubdtype(
        embeddings.dtype,
        np.floating
    ):
        raise DataValidationError(
            "Embeddings must contain floating-point values."
        )

    if not np.isfinite(embeddings).all():
        raise DataValidationError(
            "Non-finite embedding values detected."
        )

    # Cosine similarity assumes unit-normalized vectors.
    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-4,
        rtol=0
    ):
        raise DataValidationError(
            "Embeddings are not L2-normalized."
        )

    # Restore the standard date type.
    chunks["filing_date"] = pd.to_datetime(
        chunks["filing_date"]
    )

    return chunks, embeddings, config