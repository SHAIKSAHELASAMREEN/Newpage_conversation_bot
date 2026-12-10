"""Embedding backends behind one tiny interface.

* FastEmbedEmbedder - local ONNX model (default BAAI/bge-small-en-v1.5, 384-d).
  No second API key, no per-token cost, and resume text never leaves the box.
* HashingEmbedder - dependency-free hashed bag of unigrams+bigrams. Not "semantic",
  but deterministic and offline, which makes tests/CI fast and lets the app boot
  when the model can't be downloaded. `/healthz` reports which one is active so a
  silent downgrade can't hide.
"""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 768):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        from app.retrieval.tokenize import tokenize

        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = np.zeros(self.dim, dtype=np.float32)
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return np.sign(v) * np.log1p(np.abs(v))

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])[0]


class FastEmbedEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self.name = f"fastembed:{model_name}"

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), np.float32)
        return _normalize(np.array(list(self._model.passage_embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.array(list(self._model.query_embed([text]))))[0]


def build_embedder(provider: str, model_name: str) -> Embedder:
    if provider == "hashing":
        return HashingEmbedder()
    try:
        return FastEmbedEmbedder(model_name)
    except Exception as exc:  # download blocked, no disk, ...
        if provider == "fastembed":
            raise
        log.warning("fastembed unavailable (%s); falling back to hashing embedder - "
                    "retrieval quality will be noticeably lower", exc)
        return HashingEmbedder()
