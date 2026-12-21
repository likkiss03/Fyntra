"""Generate reusable, frozen ModernBERT chunk embeddings for Fyntra."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAME = "answerdotai/ModernBERT-base"
REQUIRED = ["chunk_id", "filing_id", "company", "filing_date", "chunk_text"]


def text_hash(text):
    """Whitespace-insensitive fingerprint for matching the review text."""
    return hashlib.sha256(" ".join(str(text).split()).encode("utf-8")).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_chunks(root):
    path = root / "item1a_pilot_chunks.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(REQUIRED).issubset(df.columns):
        raise ValueError(f"Missing columns: {set(REQUIRED) - set(df.columns)}")
    if df.empty or (df[REQUIRED].apply(lambda s: s.str.strip().eq(""))).any().any():
        raise ValueError("Empty dataset or missing required values.")
    if df["chunk_id"].duplicated().any():
        raise ValueError("Duplicate chunk IDs.")
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="raise").dt.strftime("%Y-%m-%d")
    if df.groupby("filing_id")[["company", "filing_date"]].nunique().gt(1).any().any():
        raise ValueError("Inconsistent company/date for the same filing ID.")
    df["text_sha256"] = df["chunk_text"].map(text_hash)
    return df


def load_embedding_bundle(root):
    """Check row alignment, source identity and normalisation before scoring."""
    folder = root / "modernbert"
    chunks = load_chunks(root)
    meta = pd.read_csv(folder / "embedding_metadata.csv", dtype=str, keep_default_na=False)
    vectors = np.load(folder / "modernbert_chunk_embeddings.npy", allow_pickle=False)
    config = json.loads((folder / "experiment_config.json").read_text(encoding="utf-8"))
    cols = ["chunk_id", "filing_id", "company", "filing_date", "text_sha256"]
    if not set(cols).issubset(meta.columns):
        raise ValueError("Embedding metadata is incomplete.")
    if meta["chunk_id"].duplicated().any() or set(meta["chunk_id"]) != set(chunks["chunk_id"]):
        raise ValueError("Embedding IDs differ from the source corpus.")
    chunks = chunks.set_index("chunk_id").loc[meta["chunk_id"]].reset_index()
    if not chunks[cols].reset_index(drop=True).equals(meta[cols].reset_index(drop=True)):
        raise ValueError("Source text or filing metadata has changed. Regenerate embeddings.")
    if (vectors.ndim != 2 or len(vectors) != len(meta)
            or vectors.shape[1] != config["embedding_dimensions"]
            or len(meta) != config["chunk_count"]):
        raise ValueError("Embedding dimensions or row count do not match configuration.")
    if not np.isfinite(vectors).all() or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Embeddings must be finite and L2-normalised.")
    if file_hash(root / "item1a_pilot_chunks.csv") != config["source_sha256"]:
        raise ValueError("Source CSV bytes changed. Use the original file or regenerate.")
    if file_hash(folder / "modernbert_chunk_embeddings.npy") != config["embeddings_sha256"]:
        raise ValueError("Embedding file hash mismatch.")
    return chunks, vectors, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="./sec_item1a_data")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--revision", default="main", help="Optionally specify a Hugging Face commit.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    # Keep GPU dependencies local to this entry point; the other two scripts
    # can import the verification functions without needing PyTorch.
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoTokenizer, AutoModel
    from tqdm.auto import tqdm

    root = Path(args.output_dir)
    folder = root / "modernbert"
    folder.mkdir(parents=True, exist_ok=True)
    source_digest = file_hash(root / "item1a_pilot_chunks.csv")
    chunks = load_chunks(root)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: select a GPU runtime in Colab.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    print(f"Chunks: {len(chunks)} | Filings: {chunks.filing_id.nunique()}")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=args.revision)
    model = AutoModel.from_pretrained(
        MODEL_NAME, revision=args.revision, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    context_limit = min(8192, int(model.config.max_position_embeddings))
    texts = chunks["chunk_text"].tolist()
    vectors, token_counts = [], []

    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), args.batch_size), desc="Embedding chunks"):
            inputs = tokenizer(texts[start:start + args.batch_size],
                               padding=True, truncation=False, return_tensors="pt")
            if inputs["input_ids"].shape[1] > context_limit:
                raise ValueError(f"Chunk at batch {start} exceeds the model context; no truncation applied.")
            token_counts.extend(inputs["attention_mask"].sum(dim=1).tolist())
            inputs = {key: value.to(device) for key, value in inputs.items()}
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())

    embeddings = np.concatenate(vectors, axis=0).astype(np.float32)
    if len(embeddings) != len(chunks) or not np.isfinite(embeddings).all():
        raise ValueError("Incomplete or non-finite embeddings.")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-4):
        raise ValueError("An embedding could not be normalised.")
    if file_hash(root / "item1a_pilot_chunks.csv") != source_digest:
        raise RuntimeError("Source changed during embedding generation.")

    meta = chunks[["chunk_id", "filing_id", "company", "filing_date", "text_sha256"]].copy()
    meta["token_count"] = token_counts
    np.save(folder / "modernbert_chunk_embeddings.npy", embeddings)
    meta.to_csv(folder / "embedding_metadata.csv", index=False)
    config = {
        "model_name": MODEL_NAME,
        "requested_revision": args.revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "pooling": "attention_masked_token_mean",
        "normalisation": "L2",
        "training_performed": False,
        "truncation": False,
        "context_limit": context_limit,
        "max_observed_tokens": max(token_counts),
        "chunk_count": len(chunks),
        "embedding_dimensions": embeddings.shape[1],
        "batch_size": args.batch_size,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "source_sha256": source_digest,
        "embeddings_sha256": file_hash(folder / "modernbert_chunk_embeddings.npy")
    }
    (folder / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    load_embedding_bundle(root)
    print("Embedding shape:", embeddings.shape)
    print("Maximum observed tokens:", max(token_counts))
    print("Validation passed. Saved:", folder)


if __name__ == "__main__":
    main()
