from typing import Any

import pytest
from fastapi.testclient import TestClient


class _FakeLLMProvider:
    def __init__(self, available: bool = True, model: str = "fake-model"):
        self._available = available
        self.model_name = model

    def is_available(self) -> bool:
        return self._available


class _FakeSettings:
    llm_provider = "fake-provider"


class FakeRAGSystem:
    """In-memory stand-in for AcademicRAGSystem so API tests don't need to load
    real embedding models, ChromaDB, or an LLM provider."""

    def __init__(self):
        self.embedding_model = object()
        self.collection = object()
        self.settings = _FakeSettings()
        self.llm_provider = _FakeLLMProvider()
        self.reranker_available = True
        self._documents: dict[str, dict[str, Any]] = {}

    def get_document_count(self) -> int:
        return sum(doc["chunk_count"] for doc in self._documents.values())

    def extract_text_from_pdf(self, pdf_bytes: bytes) -> str:
        if pdf_bytes == b"":
            return ""
        return "Extracted text from a fake PDF about machine learning."

    def add_documents(self, documents) -> int:
        for doc in documents:
            source = doc["metadata"]["source"]
            self._documents[source] = {
                "source": source,
                "chunk_count": 1,
                "file_size": doc["metadata"].get("file_size"),
                "pages": doc["metadata"].get("pages"),
            }
        return len(documents)

    def list_documents(self):
        return sorted(self._documents.values(), key=lambda d: d["source"])

    def delete_document(self, source: str) -> int:
        if source in self._documents:
            del self._documents[source]
            return 1
        return 0

    def query(
        self,
        question: str,
        top_k: int = 3,
        use_llm: bool = True,
        use_reranker: bool = True,
        use_hybrid: bool = True,
    ):
        if not self._documents:
            return {
                "answer": "No relevant information found in the knowledge base. Please upload some academic papers (PDFs) first.",
                "sources": [],
                "confidence": 0.0,
                "llm_used": False,
                "reranked": False,
                "hybrid": False,
            }
        applied_rerank = use_reranker and self.reranker_available
        return {
            "answer": f"Fake answer to: {question}",
            "sources": [
                {
                    "source": source,
                    "similarity": 0.8,
                    "bm25_score": None,
                    "rerank_score": 0.95 if applied_rerank else None,
                }
                for source in self._documents
            ],
            "confidence": 0.9,
            "llm_used": use_llm and self.llm_provider.is_available(),
            "reranked": applied_rerank,
            "hybrid": use_hybrid,
        }

    def query_stream(
        self,
        question: str,
        top_k: int = 3,
        use_llm: bool = True,
        use_reranker: bool = True,
        use_hybrid: bool = True,
    ):
        if not self._documents:
            yield {
                "type": "metadata",
                "sources": [],
                "confidence": 0.0,
                "reranked": False,
                "hybrid": False,
                "llm_used": False,
            }
            yield {
                "type": "token",
                "text": "No relevant information found in the knowledge base. Please upload some academic papers (PDFs) first.",
            }
            yield {"type": "done"}
            return

        applied_rerank = use_reranker and self.reranker_available
        llm_used = use_llm and self.llm_provider.is_available()

        yield {
            "type": "metadata",
            "sources": [
                {
                    "source": source,
                    "similarity": 0.8,
                    "bm25_score": None,
                    "rerank_score": 0.95 if applied_rerank else None,
                }
                for source in self._documents
            ],
            "confidence": 0.9,
            "reranked": applied_rerank,
            "hybrid": use_hybrid,
            "llm_used": llm_used,
        }
        for word in ["Fake ", "answer ", f"to: {question}"]:
            yield {"type": "token", "text": word}
        yield {"type": "done"}


@pytest.fixture
def fake_rag_system():
    return FakeRAGSystem()


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """slowapi's in-memory store is a module-level singleton shared across the whole pytest
    session; reset it before every test so cumulative counts from unrelated tests never bleed in."""
    from app.main import app

    app.state.limiter.reset()
    yield


@pytest.fixture
def client(fake_rag_system):
    from app.main import app, get_rag_system

    app.dependency_overrides[get_rag_system] = lambda: fake_rag_system
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
