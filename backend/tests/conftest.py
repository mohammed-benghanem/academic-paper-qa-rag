from typing import Any

import pytest
from fastapi.testclient import TestClient


class FakeRAGSystem:
    """In-memory stand-in for AcademicRAGSystem so API tests don't need to load
    real embedding models, ChromaDB, or Ollama."""

    def __init__(self):
        self.embedding_model = object()
        self.collection = object()
        self.ollama_available = True
        self.reranker_available = True
        self._documents: dict[str, dict[str, Any]] = {}

    def get_available_models(self) -> list[str]:
        return ["fake-model"]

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

    def query(self, question: str, top_k: int = 3, use_llm: bool = True, use_reranker: bool = True):
        if not self._documents:
            return {
                "answer": "No relevant information found in the knowledge base. Please upload some academic papers (PDFs) first.",
                "sources": [],
                "confidence": 0.0,
                "llm_used": False,
                "reranked": False,
            }
        applied_rerank = use_reranker and self.reranker_available
        return {
            "answer": f"Fake answer to: {question}",
            "sources": [
                {
                    "source": source,
                    "similarity": 0.8,
                    "rerank_score": 0.95 if applied_rerank else None,
                }
                for source in self._documents
            ],
            "confidence": 0.9,
            "llm_used": use_llm and self.ollama_available,
            "reranked": applied_rerank,
        }


@pytest.fixture
def fake_rag_system():
    return FakeRAGSystem()


@pytest.fixture
def client(fake_rag_system):
    from app.main import app, get_rag_system

    app.dependency_overrides[get_rag_system] = lambda: fake_rag_system
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
