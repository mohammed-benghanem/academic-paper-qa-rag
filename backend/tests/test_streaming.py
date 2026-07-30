import pytest

from app.config import Settings
from app.rag import AcademicRAGSystem


class FakeLLMProvider:
    """Stands in for a real LLMProvider so tests don't need a running Ollama/OpenAI/Anthropic backend."""

    def __init__(self, chunks: list[str], available: bool = True, fail_after: int | None = None):
        self._chunks = chunks
        self._available = available
        self._fail_after = fail_after

    def is_available(self) -> bool:
        return self._available

    @property
    def model_name(self) -> str:
        return "fake-model"

    def generate_stream(self, system_prompt: str, prompt: str):
        for i, text in enumerate(self._chunks):
            if self._fail_after is not None and i == self._fail_after:
                raise ConnectionError("Provider connection dropped")
            yield text


def make_rag(chunks: list[str], available: bool = True, fail_after: int | None = None) -> AcademicRAGSystem:
    """Build an AcademicRAGSystem without running __init__, so tests don't
    load real ML models or hit a real LLM provider."""
    rag = object.__new__(AcademicRAGSystem)
    rag.settings = Settings()
    rag.llm_provider = FakeLLMProvider(chunks, available=available, fail_after=fail_after)
    return rag


def test_stream_yields_chunks_in_order():
    rag = make_rag(["Hello", " there", "!"])
    assert list(rag.generate_answer_stream("q", ["context"])) == ["Hello", " there", "!"]


def test_non_streaming_answer_matches_joined_stream():
    rag = make_rag(["The ", "answer ", "is 42."])
    assert rag.generate_answer("q", ["context"]) == "The answer is 42."


def test_non_streaming_falls_back_to_extractive_on_error():
    rag = make_rag(["partial "], fail_after=0)
    answer = rag.generate_answer("q", ["some context"])
    assert "extractive result" in answer.lower()


def test_streaming_propagates_mid_stream_errors_after_partial_output():
    rag = make_rag(["first chunk ", "second chunk"], fail_after=1)
    chunks = []
    with pytest.raises(ConnectionError):
        for chunk in rag.generate_answer_stream("q", ["context"]):
            chunks.append(chunk)
    assert chunks == ["first chunk "]


def test_stream_falls_back_to_extractive_when_provider_unavailable():
    rag = make_rag([], available=False)
    result = list(rag.generate_answer_stream("q", []))
    assert len(result) == 1
    assert "couldn't find relevant information" in result[0].lower()
