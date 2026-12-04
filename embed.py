import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from ingest import Chunk


def load_model(name: str) -> SentenceTransformer:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(name, device=device)


def embed_chunks(model: SentenceTransformer, chunks: list[Chunk]) -> np.ndarray:
    """One normalised vector per chunk, shape (n_chunks, 1024).
    Normalised vectors mean cosine similarity is just a dot product."""
    return model.encode([c.embed_text() for c in chunks], batch_size=16,
                        normalize_embeddings=True, show_progress_bar=True,
                        convert_to_numpy=True).astype(np.float32)


def save_index(chunks: list[Chunk], vectors: np.ndarray, index_dir: Path, model_name: str) -> None:
    """vectors.npy row i belongs to line i of chunks.jsonl."""
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "vectors.npy", vectors)
    with open(index_dir / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
    meta = {"model": model_name, "dim": vectors.shape[1], "chunks": len(chunks)}
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))
