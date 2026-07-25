import re

from app.config import Settings
from app.rag import AcademicRAGSystem


def make_rag() -> AcademicRAGSystem:
    """Build an AcademicRAGSystem without running __init__, so tests don't
    load real ML models, spin up ChromaDB, or hit Ollama."""
    rag = object.__new__(AcademicRAGSystem)
    rag.settings = Settings()
    return rag


def test_chunk_text_empty_string_returns_no_chunks():
    rag = make_rag()
    assert rag.chunk_text("") == []


def test_chunk_text_short_text_is_single_chunk():
    rag = make_rag()
    text = "This is one sentence. This is another sentence."
    chunks = rag.chunk_text(text, chunk_size=512)
    assert len(chunks) == 1
    assert "one sentence" in chunks[0]


def test_chunk_text_splits_long_text_into_multiple_chunks():
    rag = make_rag()
    sentence = "Machine learning models require large amounts of labeled training data. "
    text = sentence * 100
    chunks = rag.chunk_text(text, chunk_size=50, overlap_sentences=2)
    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)


def test_chunk_text_overlap_carries_sentences_between_chunks():
    rag = make_rag()
    sentences = [f"Sentence number {i} about the study." for i in range(20)]
    text = " ".join(sentences)
    chunks = rag.chunk_text(text, chunk_size=20, overlap_sentences=2)
    assert len(chunks) > 1

    def split_sentences(chunk):
        return [s for s in re.split(r"(?<=[.!?])\s+", chunk) if s]

    tail_of_first_chunk = split_sentences(chunks[0])[-2:]
    head_of_second_chunk = split_sentences(chunks[1])[:2]
    assert tail_of_first_chunk == head_of_second_chunk
