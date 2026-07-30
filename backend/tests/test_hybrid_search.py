from app.config import Settings
from app.rag import AcademicRAGSystem


def make_rag() -> AcademicRAGSystem:
    """Build an AcademicRAGSystem without running __init__, so tests don't
    load real ML models or hit a real vector store."""
    rag = object.__new__(AcademicRAGSystem)
    rag.settings = Settings()
    return rag


def test_rrf_favors_a_doc_ranked_highly_in_both_lists():
    rag = make_rag()
    fused = rag._reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])

    assert fused["a"] > fused["c"]
    assert fused["b"] > fused["d"]
    # "a" and "b" both appear near the top of both lists, so they should be the top two overall.
    assert set(sorted(fused, key=fused.get, reverse=True)[:2]) == {"a", "b"}


def test_rrf_of_empty_lists_is_empty():
    rag = make_rag()
    assert rag._reciprocal_rank_fusion([[], []]) == {}


def test_rrf_single_list_preserves_relative_order():
    rag = make_rag()
    fused = rag._reciprocal_rank_fusion([["x", "y", "z"]])
    assert fused["x"] > fused["y"] > fused["z"]


class _FakeCollection:
    def __init__(self, ids, documents, metadatas):
        self._ids = ids
        self._documents = documents
        self._metadatas = metadatas

    def get(self, include=None):
        return {"ids": self._ids, "documents": self._documents, "metadatas": self._metadatas}


def make_rag_with_corpus() -> AcademicRAGSystem:
    rag = make_rag()
    rag.collection = _FakeCollection(
        ids=["1", "2", "3"],
        documents=[
            "The AlphaFold model predicts protein structures with high accuracy.",
            "Urban gardening improves community wellbeing and green space access.",
            "AlphaFold uses attention mechanisms similar to transformer architectures.",
        ],
        metadatas=[{"source": "a.pdf"}, {"source": "b.pdf"}, {"source": "c.pdf"}],
    )
    return rag


def test_bm25_search_ranks_exact_term_matches_above_unrelated_text():
    rag = make_rag_with_corpus()
    results = rag._bm25_search("AlphaFold protein structure", top_k=3)

    assert results
    assert results[0]["id"] == "1"
    result_ids = [r["id"] for r in results]
    assert "2" not in result_ids or results[-1]["id"] == "2"


def test_bm25_search_excludes_documents_with_zero_overlap():
    rag = make_rag_with_corpus()
    results = rag._bm25_search("gardening wellbeing", top_k=3)

    assert all(r["bm25_score"] > 0 for r in results)
    assert any(r["id"] == "2" for r in results)


def test_bm25_search_still_surfaces_rare_term_when_a_word_is_shared_by_most_documents():
    """A word shared by most documents (like "calibration" here) would otherwise get a negative
    IDF and drag the score for the document containing the actual rare query term below zero."""
    rag = make_rag()
    rag.collection = _FakeCollection(
        ids=["1", "2", "3"],
        documents=[
            "This report covers sensor calibration procedures across the facility.",
            "Calibration schedules are reviewed quarterly by the maintenance team.",
            "Equipment log: unit ZY-771, calibration value zero point zero eight three.",
        ],
        metadatas=[{"source": "a.pdf"}, {"source": "b.pdf"}, {"source": "c.pdf"}],
    )

    results = rag._bm25_search("ZY-771 calibration value", top_k=3)

    assert results
    assert results[0]["id"] == "3"
    assert all(r["bm25_score"] >= 0 for r in results)
