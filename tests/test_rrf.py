from src.rag.rrf import reciprocal_rank_fusion


def test_rrf_merges_overlapping_docs_higher():
    bm25 = ["d1", "d2", "d3"]
    dense = ["d2", "d4", "d1"]
    merged = reciprocal_rank_fusion([bm25, dense], k=60)
    top_ids = [doc_id for doc_id, _ in merged[:2]]
    assert set(top_ids) == {"d1", "d2"}
