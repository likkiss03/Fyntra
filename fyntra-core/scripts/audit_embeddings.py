"""Audit the existing ModernBERT embedding bundle."""

import argparse
import json
from pathlib import Path

import numpy as np

from fyntra.contracts import load_chunks, DataValidationError

from fyntra.representations.bundle import (
    load_embedding_bundle,
    text_hash
)


def corpus_identity(chunks):

    data = chunks.copy()

    data["text_sha256"] = (
        data["chunk_text"].map(text_hash)
    )

    columns = [
        "chunk_id",
        "filing_id",
        "company",
        "filing_date",
        "chunk_number",
        "word_count",
        "text_sha256"
    ]

    return data[columns].sort_values(
        "chunk_id"
    ).reset_index(drop=True)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="./data/pilot"
    )

    parser.add_argument(
        "--reference-chunks",
        required=True
    )

    args = parser.parse_args()

    chunks, embeddings, config = (
        load_embedding_bundle(args.data_dir)
    )

    original_chunks = load_chunks(
        args.reference_chunks
    )

    if not corpus_identity(chunks).equals(
        corpus_identity(original_chunks)
    ):
        raise DataValidationError(
            "Downloaded embedding corpus differs "
            "from the locally validated corpus."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    summary = {
        "model_name": config["model_name"],
        "model_revision": config.get("resolved_revision"),
        "chunks": len(chunks),
        "filings": chunks["filing_id"].nunique(),
        "companies": chunks["company"].nunique(),
        "embedding_shape": list(embeddings.shape),
        "embedding_dtype": str(embeddings.dtype),
        "minimum_vector_norm": float(norms.min()),
        "maximum_vector_norm": float(norms.max()),
        "non_finite_values": int(
            (~np.isfinite(embeddings)).sum()
        ),
        "source_checksum_valid": True,
        "embedding_checksum_valid": True,
        "row_alignment_valid": True,
        "local_corpus_matches": True
    }

    output_dir = Path("runs") / "embedding_audit"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "embedding_audit.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("=" * 60)
    print("FYNTRA - EMBEDDING BUNDLE AUDIT")
    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nSaved:", output_path)

    print("\nEmbedding validation completed successfully.")


if __name__ == "__main__":
    main()