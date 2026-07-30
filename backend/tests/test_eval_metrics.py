from scripts.evaluate_retrieval import mean_reciprocal_rank, recall_at_k


def test_recall_at_k_is_perfect_when_every_expected_source_is_retrieved():
    retrieved = [["a.pdf", "b.pdf"], ["c.pdf"]]
    expected = ["a.pdf", "c.pdf"]
    assert recall_at_k(retrieved, expected) == 1.0


def test_recall_at_k_counts_only_hits():
    retrieved = [["a.pdf", "b.pdf"], ["x.pdf"]]
    expected = ["a.pdf", "c.pdf"]
    assert recall_at_k(retrieved, expected) == 0.5


def test_recall_at_k_is_zero_when_nothing_matches():
    retrieved = [["x.pdf"], ["y.pdf"]]
    expected = ["a.pdf", "b.pdf"]
    assert recall_at_k(retrieved, expected) == 0.0


def test_mrr_is_one_when_expected_source_is_always_first():
    retrieved = [["a.pdf", "b.pdf"], ["c.pdf"]]
    expected = ["a.pdf", "c.pdf"]
    assert mean_reciprocal_rank(retrieved, expected) == 1.0


def test_mrr_penalizes_lower_rank_hits():
    retrieved = [["b.pdf", "a.pdf"]]
    expected = ["a.pdf"]
    assert mean_reciprocal_rank(retrieved, expected) == 0.5


def test_mrr_is_zero_for_a_miss():
    retrieved = [["x.pdf", "y.pdf"]]
    expected = ["a.pdf"]
    assert mean_reciprocal_rank(retrieved, expected) == 0.0


def test_mrr_averages_across_mixed_hits_and_misses():
    retrieved = [["a.pdf"], ["x.pdf"], ["b.pdf", "a.pdf"]]
    expected = ["a.pdf", "a.pdf", "a.pdf"]
    # ranks: 1 -> 1.0, miss -> 0.0, rank 2 -> 0.5
    assert mean_reciprocal_rank(retrieved, expected) == (1.0 + 0.0 + 0.5) / 3
