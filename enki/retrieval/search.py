"""Hybrid search entry: exact + BM25 + semantic -> RRF fusion (config versioned)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, cast

from enki.graph.store import GraphStore
from enki.index.bm25 import Bm25Index
from enki.index.embeddings import Embedder
from enki.index.vector_store import VectorStore
from enki.observability.trace import TraceStore
from enki.retrieval.classify import CLASS_CHANNELS, classify
from enki.retrieval.fusion import RetrievalConfig, rrf_fuse


@dataclass
class SearchResult:
    unit_id: str
    node_id: str
    name: str
    fqname: str
    kind: str
    file_path: str
    score: float
    sources: list[str]


class HybridSearcher:
    """Runs channels per query class, fuses via RRF, writes a trace."""

    def __init__(
        self,
        store: GraphStore,
        bm25: Bm25Index,
        vectors: VectorStore | None,
        embedder: Embedder | None,
        repo_id: str,
        config: RetrievalConfig | None = None,
        traces: TraceStore | None = None,
    ) -> None:
        self.store = store
        self.bm25 = bm25
        self.vectors = vectors
        self.embedder = embedder
        self.repo_id = repo_id
        self.config = config or RetrievalConfig()
        self.traces = traces

    # -- channels ------------------------------------------------------------

    def _exact_channel(self, query: str, limit: int) -> list[dict[str, object]]:
        rows = self.store.find_symbols(query, repo_id=self.repo_id, limit=limit)
        out: list[dict[str, object]] = []
        for r in rows:
            out.append(
                {
                    "unit_id": r["node_id"],
                    "node_id": r["node_id"],
                    "name": r["name"],
                    "fqname": r["fqname"],
                    "kind": r["kind"],
                    "file_path": r["file_path"],
                    "score": 1.0,
                }
            )
        return out

    def _bm25_channel(self, query: str, limit: int) -> list[dict[str, object]]:
        hits = self.bm25.search(query, limit=limit)
        return [
            h
            for h in hits
            if float(cast(Any, h.get("score", 0.0))) >= self.config.bm25_min_score
        ]

    def _semantic_channel(self, query: str, limit: int) -> list[dict[str, object]]:
        if self.vectors is None or self.embedder is None:
            return []
        vec = self.embedder.embed_one(query)
        hits = self.vectors.search(vec, limit=limit)
        out: list[dict[str, object]] = []
        for h in hits:
            dist = float(cast(Any, h.get("distance", 2.0)))
            if dist > self.config.semantic_max_distance:
                continue  # score gate: far vectors are noise for fusion
            raw_id = str(h["unit_id"])
            # continuation chunk key: `<unit_id>#<i>` -> resolve to the symbol
            node_id = raw_id.split("#", 1)[0] if "#" in raw_id else raw_id
            node = self.store.get_node(node_id)
            if node is None:
                continue
            out.append(
                {
                    "unit_id": node_id,
                    "node_id": node_id,
                    "name": node.name,
                    "fqname": node.fqname,
                    "kind": node.kind.value,
                    "file_path": node.file_path,
                    "score": 1.0 - dist,
                    "chunk": raw_id if "#" in raw_id else None,
                }
            )
        return out

    # -- entry ---------------------------------------------------------------

    def search(self, query: str, task_class: str | None = None) -> list[SearchResult]:
        t0 = time.monotonic()
        cls = task_class or classify(query)
        channels = CLASS_CHANNELS.get(cls, ("bm25", "semantic"))
        ranked: dict[str, list[dict[str, object]]] = {}
        hits: dict[str, int] = {}
        for ch in channels:
            limit = self.config.channel_limits.get(ch, 20)
            if ch == "exact":
                res = self._exact_channel(query, limit)
            elif ch == "bm25":
                res = self._bm25_channel(query, limit)
            elif ch == "semantic":
                res = self._semantic_channel(query, limit)
            else:
                continue
            ranked[ch] = res
            hits[ch] = len(res)

        fused = cast(list[dict[str, Any]], rrf_fuse(ranked, self.config))
        results = [
            SearchResult(
                unit_id=str(r["unit_id"]),
                node_id=str(r["node_id"]),
                name=str(r.get("name", "")),
                fqname=str(r.get("fqname", "")),
                kind=str(r.get("kind", "")),
                file_path=str(r.get("file_path", "")),
                score=float(cast(Any, r.get("score", 0.0))),
                sources=[str(x) for x in cast(list[Any], r.get("_sources", []))],
            )
            for r in fused
        ]
        if self.traces is not None:
            self.traces.record(
                query=query,
                task_class=cls,
                config_version=f"retrieval-v{self.config.version}",
                channel_hits=hits,
                fusion=[{"unit_id": r.unit_id, "score": r.score} for r in results[:10]],
                latency_ms=(time.monotonic() - t0) * 1000,
            )
        return results