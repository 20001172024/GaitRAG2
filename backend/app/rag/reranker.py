"""Cross-encoder reranking.

A bi-encoder (the embedding model) embeds query and passage separately, so it
cannot compare their words directly. A cross-encoder reads the pair together and
scores relevance with full attention between them: more accurate, but one model
pass per pair. So it only rescores the few fused candidates, never the corpus.

The model runs with ONNX Runtime, not PyTorch (see `app.rag.onnx_models`): the
same full-precision weights and scores, in a fraction of the memory.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Protocol


class Reranker(Protocol):
    """Scores (query, passage) pairs; higher = more relevant."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        """One relevance score per passage."""
        ...


class CrossEncoderReranker:
    """Cross-encoder on CPU with ONNX Runtime.

    Default: cross-encoder/ms-marco-MiniLM-L6-v2 (~22M parameters, fast on CPU).
    Alternative: BAAI/bge-reranker-base (~278M parameters, ~7x slower here).
    Pairs longer than 512 tokens are truncated, longest part first.
    """

    # Small batches cap peak memory: attention activations grow with batch x length^2.
    batch_size = 4

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
        from app.rag.onnx_models import OnnxModel

        self.model = OnnxModel.load(model_name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Relevance logits for each (query, passage) pair."""
        from app.rag.onnx_models import length_sorted_batches

        if not passages:
            return []
        encodings = self.model.tokenizer.encode_batch([(query, p) for p in passages])
        scores = [0.0] * len(passages)
        for batch in length_sorted_batches([len(e.ids) for e in encodings], self.batch_size):
            logits = self.model.run([encodings[i] for i in batch])
            for i, logit in zip(batch, logits[:, 0], strict=True):
                scores[i] = float(logit)
        return scores


class KeywordOverlapReranker:
    """Model-free stand-in for tests: fraction of query words found in the passage."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Share of distinct query words present in each passage."""
        words = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [
            len(words & set(re.findall(r"[a-z0-9]+", p.lower()))) / max(1, len(words))
            for p in passages
        ]


@lru_cache(maxsize=2)
def get_reranker(model_name: str) -> Reranker:
    """Load (once) the configured cross-encoder."""
    return CrossEncoderReranker(model_name)
