from app.config import Settings
from app.rag import AcademicRAGSystem


class FakeCrossEncoder:
    """Scores a pair higher when the passage text contains 'MATCH'."""

    def predict(self, pairs):
        return [5.0 if "MATCH" in text else -5.0 for _, text in pairs]


def make_rag() -> AcademicRAGSystem:
    """Build an AcademicRAGSystem without running __init__, so tests don't
    load the real cross-encoder model."""
    rag = object.__new__(AcademicRAGSystem)
    rag.settings = Settings()
    rag.reranker = FakeCrossEncoder()
    return rag


def test_rerank_reorders_by_cross_encoder_score():
    rag = make_rag()
    candidates = [
        {"text": "unrelated filler text", "metadata": {}, "similarity": 0.9, "rerank_score": None},
        {"text": "the actual MATCH passage", "metadata": {}, "similarity": 0.5, "rerank_score": None},
    ]

    reranked = rag.rerank("query", candidates, top_k=2)

    assert reranked[0]["text"] == "the actual MATCH passage"
    assert reranked[1]["text"] == "unrelated filler text"


def test_rerank_scores_are_bounded_between_0_and_1():
    rag = make_rag()
    candidates = [
        {"text": "MATCH", "metadata": {}, "similarity": 0.1, "rerank_score": None},
        {"text": "no hit here", "metadata": {}, "similarity": 0.9, "rerank_score": None},
    ]

    reranked = rag.rerank("q", candidates, top_k=2)

    for candidate in reranked:
        assert 0.0 <= candidate["rerank_score"] <= 1.0


def test_rerank_truncates_to_top_k():
    rag = make_rag()
    candidates = [
        {"text": f"MATCH passage {i}", "metadata": {}, "similarity": 0.5, "rerank_score": None}
        for i in range(5)
    ]

    reranked = rag.rerank("q", candidates, top_k=2)

    assert len(reranked) == 2


def test_rerank_empty_candidates_returns_empty_list():
    rag = make_rag()
    assert rag.rerank("q", [], top_k=3) == []
