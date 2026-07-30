import hashlib
import io
import logging
import math
import re
from typing import Any

import chromadb
import ollama
import pypdf
import requests
from sentence_transformers import CrossEncoder, SentenceTransformer

from .config import Settings, get_settings

logger = logging.getLogger(__name__)


class AcademicRAGSystem:
    """Retrieval-Augmented Generation pipeline for academic PDF papers.

    Pipeline: PDF text extraction -> sentence-aware chunking -> embedding ->
    ChromaDB storage -> semantic retrieval -> (optional) LLM-generated answer.
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.embedding_model: SentenceTransformer | None = None
        self.chroma_client = None
        self.collection = None
        self.ollama_available = False
        self.ollama_client: ollama.Client | None = None
        self.available_models: list[str] = []
        self.reranker: CrossEncoder | None = None
        self.reranker_available = False

        self._initialize_components()

    def _initialize_components(self):
        try:
            logger.info(f"Loading embedding model '{self.settings.embedding_model_name}'...")
            self.embedding_model = SentenceTransformer(self.settings.embedding_model_name)

            logger.info(f"Initializing ChromaDB at '{self.settings.chroma_persist_dir}'...")
            self.chroma_client = chromadb.PersistentClient(path=self.settings.chroma_persist_dir)

            # Cosine similarity gives meaningful, bounded confidence scores.
            self.collection = self.chroma_client.get_or_create_collection(
                name=self.settings.collection_name,
                metadata={"description": "Academic papers for Q&A system", "hnsw:space": "cosine"},
            )

            self._initialize_ollama()
            self._initialize_reranker()

            logger.info("RAG system initialized successfully")
        except Exception:
            logger.exception("Error initializing RAG system")
            raise

    def _initialize_reranker(self):
        try:
            logger.info(f"Loading re-ranker model '{self.settings.reranker_model_name}'...")
            self.reranker = CrossEncoder(self.settings.reranker_model_name)
            self.reranker_available = True
        except Exception:
            logger.exception("Re-ranker model failed to load; falling back to vector search only")
            self.reranker = None
            self.reranker_available = False

    def _initialize_ollama(self):
        try:
            response = requests.get(
                f"{self.settings.ollama_host}/api/tags",
                timeout=self.settings.ollama_timeout_seconds,
            )
            if response.status_code == 200:
                models_data = response.json().get("models", [])
                self.available_models = [model["name"] for model in models_data]

                if self.available_models:
                    self.ollama_available = True
                    self.ollama_client = ollama.Client(host=self.settings.ollama_host)
                    logger.info(f"Ollama available. Models: {self.available_models}")
                else:
                    logger.warning("Ollama is running but no models are pulled")
                    self.ollama_available = False
            else:
                logger.warning("Ollama did not respond with HTTP 200")
                self.ollama_available = False
        except requests.RequestException as e:
            logger.warning(f"Ollama not available: {e}")
            self.ollama_available = False

    def _select_model(self) -> str | None:
        if not self.available_models:
            return None
        preferred = self.settings.ollama_default_model
        if preferred and preferred in self.available_models:
            return preferred
        return self.available_models[0]

    def extract_text_from_pdf(self, pdf_bytes: bytes) -> str:
        """Extract text from a PDF file's raw bytes."""
        try:
            pdf_reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
            pages = [page.extract_text() or "" for page in pdf_reader.pages]
            return "\n".join(pages)
        except Exception:
            logger.exception("Error extracting text from PDF")
            raise

    def chunk_text(self, text: str, chunk_size: int | None = None, overlap_sentences: int | None = None) -> list[str]:
        """Split text into overlapping, sentence-aligned chunks of roughly `chunk_size` words."""
        chunk_size = chunk_size or self.settings.chunk_size_words
        overlap_sentences = overlap_sentences if overlap_sentences is not None else self.settings.chunk_overlap_sentences

        sentences = re.split(r"(?<=[.!?])\s+", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return [text] if text.strip() else []

        chunks = []
        current_chunk: list[str] = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence.split())
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = current_chunk[-overlap_sentences:] if overlap_sentences else []
                current_length = sum(len(s.split()) for s in current_chunk)

            current_chunk.append(sentence)
            current_length += sentence_length

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def add_documents(self, documents: list[dict[str, Any]]):
        """Chunk, embed, and store documents in the vector database."""
        try:
            texts, metadatas, ids = [], [], []

            for doc in documents:
                text = doc["text"]
                metadata = doc["metadata"]
                doc_id = doc["id"]

                chunks = self.chunk_text(text)

                for i, chunk in enumerate(chunks):
                    texts.append(chunk)
                    metadatas.append(
                        {
                            **metadata,
                            "chunk_id": i,
                            "total_chunks": len(chunks),
                            "source": metadata.get("source", "Unknown"),
                        }
                    )
                    ids.append(hashlib.md5(f"{doc_id}_{i}".encode()).hexdigest())

            if texts:
                embeddings = self.embedding_model.encode(texts, normalize_embeddings=True).tolist()
                self.collection.add(embeddings=embeddings, documents=texts, metadatas=metadatas, ids=ids)
                logger.info(f"Added {len(texts)} chunks from {len(documents)} document(s)")

            return len(texts)
        except Exception:
            logger.exception("Error adding documents")
            raise

    def search(self, query: str, top_k: int = 3, use_reranker: bool = True) -> list[dict[str, Any]]:
        """Search for relevant chunks. Returns dicts with text/metadata/similarity/rerank_score, most relevant first."""
        try:
            if self.collection.count() == 0:
                return []

            apply_rerank = use_reranker and self.reranker_available

            if apply_rerank:
                candidate_k = min(
                    self.collection.count(),
                    max(top_k, top_k * self.settings.rerank_candidate_multiplier),
                    self.settings.rerank_max_candidates,
                )
            else:
                candidate_k = min(top_k, self.collection.count())

            query_embedding = self.embedding_model.encode([query], normalize_embeddings=True).tolist()

            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=candidate_k,
                include=["documents", "metadatas", "distances"],
            )

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            # Cosine distance -> similarity in [0, 1] (clamped for numerical safety).
            similarities = [max(0.0, min(1.0, 1 - d)) for d in distances]

            candidates = [
                {"text": doc, "metadata": meta, "similarity": sim, "rerank_score": None}
                for doc, meta, sim in zip(documents, metadatas, similarities, strict=True)
            ]

            if apply_rerank:
                return self.rerank(query, candidates, top_k)
            return candidates[:top_k]
        except Exception:
            logger.exception("Error searching")
            return []

    def rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        """Re-score candidates with the cross-encoder and return the top_k, most relevant first."""
        if not candidates:
            return []

        pairs = [[query, c["text"]] for c in candidates]
        raw_scores = self.reranker.predict(pairs)

        for candidate, raw_score in zip(candidates, raw_scores, strict=True):
            # ms-marco cross-encoders output unbounded logits; squash to [0, 1] to match the similarity scale.
            candidate["rerank_score"] = 1 / (1 + math.exp(-float(raw_score)))

        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        return candidates[:top_k]

    def generate_answer_with_ollama(self, question: str, context: list[str]) -> str:
        try:
            model = self._select_model()
            if not model:
                return self.generate_simple_answer(question, context)

            context_text = "\n\n".join(f"Source {i + 1}: {doc}" for i, doc in enumerate(context))

            system_prompt = """You are an expert academic research assistant. Your task is to provide accurate, comprehensive answers based ONLY on the provided context from academic papers.

IMPORTANT GUIDELINES:
1. Answer using ONLY the information from the provided context
2. If the context doesn't contain relevant information, clearly state: "Based on the provided documents, I cannot find specific information about this topic."
3. Provide well-structured, comprehensive answers
4. Use academic tone and proper formatting
5. When possible, reference which source contained the information
6. Do not add any information not present in the context
7. If the question is complex, break down the answer into logical sections"""

            prompt = f"""CONTEXT FROM ACADEMIC PAPERS:
{context_text}

QUESTION: {question}

Based strictly on the context above, please provide a comprehensive answer:"""

            response = self.ollama_client.generate(
                model=model,
                prompt=prompt,
                system=system_prompt,
                options={
                    "temperature": self.settings.llm_temperature,
                    "top_k": 40,
                    "top_p": 0.9,
                    "num_predict": self.settings.llm_num_predict,
                },
            )

            return response["response"]
        except Exception:
            logger.exception("Error generating answer with Ollama")
            return self.generate_simple_answer(question, context)

    def generate_simple_answer(self, question: str, context: list[str]) -> str:
        """Extractive fallback answer used when no LLM is available."""
        if not context:
            return "I couldn't find relevant information in the uploaded documents to answer this question."

        context_summary = "\n".join(f"- {doc[:250]}..." for doc in context)

        return f"""**Based on semantic search of your academic papers:**

**Question:** {question}

**Relevant information found:**
{context_summary}

**Note:** This is an extractive result. Start Ollama with a pulled model for AI-generated answers."""

    def query(self, question: str, top_k: int = 3, use_llm: bool = True, use_reranker: bool = True) -> dict[str, Any]:
        try:
            search_results = self.search(question, top_k, use_reranker)

            if not search_results:
                return {
                    "answer": "No relevant information found in the knowledge base. Please upload some academic papers (PDFs) first.",
                    "sources": [],
                    "confidence": 0.0,
                    "llm_used": False,
                    "reranked": False,
                }

            documents = [r["text"] for r in search_results]
            applied_rerank = any(r["rerank_score"] is not None for r in search_results)

            sources = []
            seen_sources = set()
            for r in search_results:
                source = r["metadata"].get("source", "Unknown")
                if source in seen_sources:
                    continue
                seen_sources.add(source)
                sources.append(
                    {
                        "source": source,
                        "similarity": round(r["similarity"], 4),
                        "rerank_score": round(r["rerank_score"], 4) if r["rerank_score"] is not None else None,
                    }
                )

            if use_llm and self.ollama_available:
                answer = self.generate_answer_with_ollama(question, documents)
                llm_used = self._select_model() is not None
            else:
                answer = self.generate_simple_answer(question, documents)
                llm_used = False

            if applied_rerank:
                confidence = sum(r["rerank_score"] for r in search_results) / len(search_results)
            else:
                confidence = sum(r["similarity"] for r in search_results) / len(search_results)

            return {
                "answer": answer,
                "sources": sources,
                "confidence": round(confidence, 4),
                "llm_used": llm_used,
                "reranked": applied_rerank,
            }
        except Exception as e:
            logger.exception("Error in query")
            return {
                "answer": f"Error processing query: {e}",
                "sources": [],
                "confidence": 0.0,
                "llm_used": False,
                "reranked": False,
            }

    def get_document_count(self) -> int:
        try:
            return self.collection.count()
        except Exception:
            return 0

    def list_documents(self) -> list[dict[str, Any]]:
        """Return one summary entry per uploaded source document."""
        try:
            data = self.collection.get(include=["metadatas"])
            summaries: dict[str, dict[str, Any]] = {}

            for metadata in data.get("metadatas", []):
                source = metadata.get("source", "Unknown")
                if source not in summaries:
                    summaries[source] = {
                        "source": source,
                        "chunk_count": 0,
                        "file_size": metadata.get("file_size"),
                        "pages": metadata.get("pages"),
                    }
                summaries[source]["chunk_count"] += 1

            return sorted(summaries.values(), key=lambda d: d["source"])
        except Exception:
            logger.exception("Error listing documents")
            return []

    def delete_document(self, source: str) -> int:
        """Delete all chunks belonging to a source document. Returns the number of chunks removed."""
        try:
            existing = self.collection.get(where={"source": source}, include=[])
            ids = existing.get("ids", [])
            if ids:
                self.collection.delete(ids=ids)
            return len(ids)
        except Exception:
            logger.exception(f"Error deleting document '{source}'")
            raise

    def get_available_models(self) -> list[str]:
        return self.available_models
