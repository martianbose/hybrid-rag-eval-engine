"""Hybrid retriever combining BM25 lexical scoring, Qdrant dense search, and RRF."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Protocol, Sequence

from rank_bm25 import BM25Okapi
from src.rag.rrf import reciprocal_rank_fusion


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    text: str
    metadata: dict[str, str]


class DenseSearchClient(Protocol):
    def search_ids(self, query: str, top_k: int) -> list[str]:
        """Return ordered document IDs matching the query."""


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        dense_client: DenseSearchClient | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.chunks: dict[str, DocumentChunk] = {c.doc_id: c for c in chunks}
        self._ordered_ids: list[str] = [c.doc_id for c in chunks]
        self._corpus_tokens = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens) if chunks else None
        self.dense_client = dense_client
        self.rrf_k = rrf_k

    def bm25_search(self, query: str, top_k: int = 10) -> list[str]:
        if not self._bm25 or not self._ordered_ids:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            zip(self._ordered_ids, scores),
            key=lambda item: item[1],
            reverse=True,
        )
        return [doc_id for doc_id, _ in ranked[:top_k]]

    def retrieve(self, query: str, top_k: int = 5, candidate_k: int = 10) -> list[tuple[DocumentChunk, float]]:
        rankings: list[list[str]] = [self.bm25_search(query, top_k=candidate_k)]
        if self.dense_client is not None:
            rankings.append(self.dense_client.search_ids(query, top_k=candidate_k))

        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        results: list[tuple[DocumentChunk, float]] = []
        for doc_id, score in fused[:top_k]:
            chunk = self.chunks.get(doc_id)
            if chunk is not None:
                results.append((chunk, score))
        return results


def make_qdrant_dense_client(
    client: object,
    collection_name: str,
    embed_fn: Callable[[str], list[float]],
) -> DenseSearchClient:
    """Adapter wrapping a qdrant_client.QdrantClient instance."""

    class _QdrantAdapter:
        def search_ids(self, query: str, top_k: int) -> list[str]:
            vector = embed_fn(query)
            response = client.query_points(  # type: ignore[attr-defined]
                collection_name=collection_name,
                query=vector,
                limit=top_k,
            )
            points = getattr(response, "points", response)
            ids: list[str] = []
            for pt in points:
                payload = getattr(pt, "payload", None) or {}
                doc_id = payload.get("doc_id") or str(getattr(pt, "id", ""))
                if doc_id:
                    ids.append(doc_id)
            return ids

    return _QdrantAdapter()
