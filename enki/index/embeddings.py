"""Embedding provider: fastembed (local, ONNX) behind Embedder interface.

Scale (BGE-M3 on GPU worker) lands later behind the same interface.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    """Interface: text -> float32 vectors."""

    model_name: str
    dim: int

    def embed(self, texts: Iterable[str]) -> list[NDArray[np.float32]]:
        raise NotImplementedError

    def embed_one(self, text: str) -> NDArray[np.float32]:
        return self.embed([text])[0]


class FastEmbedProvider(Embedder):
    """Local ONNX embeddings via fastembed (lazy model load)."""

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        cache_dir: str | None = None,
        cuda: bool = False,
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.cuda = cuda
        self.threads = threads
        self._model: object | None = None
        self._lock = threading.Lock()
        self.dim = 384 if model_name == _DEFAULT_MODEL else 0

    def _get_model(self) -> object:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding  # lazy import (heavy)

                    self._model = TextEmbedding(
                        model_name=self.model_name,
                        cache_dir=self.cache_dir,
                        cuda=self.cuda,
                        threads=self.threads,
                    )
        return self._model

    def embed(self, texts: Iterable[str]) -> list[NDArray[np.float32]]:
        model = self._get_model()
        vecs = [np.asarray(v, dtype=np.float32) for v in model.embed(list(texts))]  # type: ignore[attr-defined]
        if vecs and not self.dim:
            self.dim = int(vecs[0].shape[0])
        return vecs