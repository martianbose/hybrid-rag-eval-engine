from src.rag.hybrid_retriever import DocumentChunk, HybridRetriever


class FakeDenseClient:
    def search_ids(self, query: str, top_k: int) -> list[str]:
        return ["c3", "c1", "c2"][:top_k]


def test_hybrid_retriever_fuses_bm25_and_dense():
    chunks = [
        DocumentChunk("c1", "Qdrant vector database HNSW indexing latency", {"page": "1"}),
        DocumentChunk("c2", "BM25 lexical term matching for exact IDs", {"page": "2"}),
        DocumentChunk("c3", "Reciprocal rank fusion merges hybrid retrieval", {"page": "3"}),
    ]
    retriever = HybridRetriever(chunks=chunks, dense_client=FakeDenseClient(), rrf_k=60)
    hits = retriever.retrieve("Qdrant vector indexing", top_k=2, candidate_k=3)
    hit_ids = [chunk.doc_id for chunk, _ in hits]
    assert hit_ids[0] == "c1"
    assert len(hits) == 2
