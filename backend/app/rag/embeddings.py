"""Text embeddings for retrieval.

- Default model: BAAI/bge-small-en-v1.5 (384-d). Small enough to run on CPU in
  the demo, strong on retrieval benchmarks for its size.
- Embeddings are L2-normalized, so cosine similarity = dot product, which matches
  the pgvector `vector_cosine_ops` index.
- bge v1.5 recommends an instruction prefix on *queries* (not passages) for
  short-query -> passage retrieval.
- Passages are embedded with a "title > section" header so a chunk like
  "values were higher in older adults" keeps its context.
- The model runs with ONNX Runtime, not PyTorch (see `app.rag.onnx_models`): the
  same full-precision weights and outputs, in a fraction of the memory.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

from app.db.models import EMBEDDING_DIM

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def passage_text(title: str, section: str | None, text: str) -> str:
    """Text actually embedded for a chunk: context header + chunk text."""
    header = f"{title} > {section}" if section else title
    return f"{header}\n{text}"


class Embedder(Protocol):
    """What the ingestion and retrieval code needs from an embedding model."""

    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) array of unit vectors."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return a (dim,) unit vector."""
        ...

    def count_tokens(self, text: str) -> int:
        """Number of model tokens in `text` (without special tokens)."""
        ...


class BgeEmbedder:
    """bge embedding model on CPU with ONNX Runtime: [CLS] vector, L2-normalized."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32):
        from tokenizers import Tokenizer

        from app.rag.onnx_models import OnnxModel

        self.model = OnnxModel.load(model_name)
        self.batch_size = batch_size
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""
        # A copy without truncation or padding, for counting: counting long texts is
        # fine; only *embedding* them truncates (at 512 tokens).
        self._counter = Tokenizer.from_str(self.model.tokenizer.to_str())
        self._counter.no_truncation()
        self._counter.no_padding()
        self.dim = int(self.embed_query("dimension probe").shape[0])

    def _embed(self, texts: list[str]) -> np.ndarray:
        from app.rag.onnx_models import length_sorted_batches

        encodings = self.model.tokenizer.encode_batch(texts)
        parts: dict[int, np.ndarray] = {}
        for batch in length_sorted_batches([len(e.ids) for e in encodings], self.batch_size):
            cls = self.model.run([encodings[i] for i in batch])[:, 0, :]  # bge: [CLS] pooling
            for i, vector in zip(
                batch, cls / np.linalg.norm(cls, axis=1, keepdims=True), strict=True
            ):
                parts[i] = vector
        return np.stack([parts[i] for i in range(len(texts))]).astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed passages in batches."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a search query (with the bge instruction prefix)."""
        return self._embed([self.query_prefix + text])[0]

    def count_tokens(self, text: str) -> int:
        """Count tokens with the model's own tokenizer."""
        return len(self._counter.encode(text, add_special_tokens=False).ids)


class HashingEmbedder:
    """Deterministic, model-free embedder for tests (feature hashing of words).

    Texts sharing words get similar vectors, which is enough to test storage
    and search plumbing without downloading a model.
    """

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)  # noqa: S324 - not security
            v[h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed passages."""
        return np.stack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a query."""
        return self._vector(text)

    def count_tokens(self, text: str) -> int:
        """Whitespace token count."""
        return len(text.split())


@lru_cache(maxsize=2)
def get_embedder(model_name: str) -> Embedder:
    """Load (once) the configured embedding model."""
    return BgeEmbedder(model_name)
