import hashlib
import io
import logging
import math
import re
from collections.abc import Iterator
from typing import Any

import chromadb
import pypdf
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .config import Settings, get_settings
from .llm_providers import LLMProvider, create_llm_provider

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
        self.llm_provider: LLMProvider | None = None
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

            logger.info(f"Initializing LLM provider '{self.settings.llm_provider}'...")
            self.llm_provider = create_llm_provider(self.settings)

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

    def search(
        self, query: str, top_k: int = 3, use_reranker: bool = True, use_hybrid: bool = True
    ) -> list[dict[str, Any]]:
        """Search for relevant chunks. Returns dicts with text/metadata/similarity/bm25_score/rerank_score,
        most relevant first."""
        try:
            if self.collection.count() == 0:
                return []

            apply_rerank = use_reranker and self.reranker_available
            apply_wide_pool = apply_rerank or use_hybrid

            if apply_wide_pool:
                candidate_k = min(
                    self.collection.count(),
                    max(top_k, top_k * self.settings.rerank_candidate_multiplier),
                    self.settings.rerank_max_candidates,
                )
            else:
                candidate_k = min(top_k, self.collection.count())

            vector_candidates = self._vector_search(query, candidate_k)

            if use_hybrid:
                bm25_candidates = self._bm25_search(query, candidate_k)
                candidates = self._fuse_hybrid_candidates(vector_candidates, bm25_candidates, candidate_k)
            else:
                candidates = vector_candidates

            if apply_rerank:
                return self.rerank(query, candidates, top_k)
            return candidates[:top_k]
        except Exception:
            logger.exception("Error searching")
            return []

    def _vector_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Bi-encoder cosine-similarity search over the vector store."""
        query_embedding = self.embedding_model.encode([query], normalize_embeddings=True).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        # Cosine distance -> similarity in [0, 1] (clamped for numerical safety).
        similarities = [max(0.0, min(1.0, 1 - d)) for d in distances]

        return [
            {"id": doc_id, "text": doc, "metadata": meta, "similarity": sim, "bm25_score": None, "rerank_score": None}
            for doc_id, doc, meta, sim in zip(ids, documents, metadatas, similarities, strict=True)
        ]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def _bm25_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Lexical (keyword) search over the full corpus via BM25."""
        corpus = self.collection.get(include=["documents", "metadatas"])
        ids = corpus.get("ids", [])
        documents = corpus.get("documents", [])
        metadatas = corpus.get("metadatas", [])

        if not documents:
            return []

        bm25 = BM25Okapi([self._tokenize(doc) for doc in documents])
        # rank_bm25's classic Robertson-Sparck Jones IDF goes negative for terms that appear in
        # most/all documents (common in small corpora), which can swamp genuinely rare-term matches
        # with a negative score. Production BM25 implementations (Elasticsearch, Lucene) floor IDF at
        # 0 to avoid this; do the same here.
        bm25.idf = {term: max(0.0, idf) for term, idf in bm25.idf.items()}
        scores = bm25.get_scores(self._tokenize(query))

        ranked_indices = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)[:top_k]

        return [
            {
                "id": ids[i],
                "text": documents[i],
                "metadata": metadatas[i],
                "similarity": None,
                "bm25_score": float(scores[i]),
                "rerank_score": None,
            }
            for i in ranked_indices
            if scores[i] > 0
        ]

    @staticmethod
    def _reciprocal_rank_fusion(ranked_id_lists: list[list[str]], k: int = 60) -> dict[str, float]:
        """Combine multiple rankings into one fused score per id, favoring ids that rank highly in more than one list."""
        scores: dict[str, float] = {}
        for ranked_ids in ranked_id_lists:
            for rank, doc_id in enumerate(ranked_ids):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return scores

    def _fuse_hybrid_candidates(
        self, vector_candidates: list[dict[str, Any]], bm25_candidates: list[dict[str, Any]], top_k: int
    ) -> list[dict[str, Any]]:
        """Merge vector and BM25 candidates by id, ranked by Reciprocal Rank Fusion."""
        by_id = {c["id"]: dict(c) for c in vector_candidates}
        for c in bm25_candidates:
            if c["id"] in by_id:
                by_id[c["id"]]["bm25_score"] = c["bm25_score"]
            else:
                by_id[c["id"]] = c

        fused_scores = self._reciprocal_rank_fusion(
            [[c["id"] for c in vector_candidates], [c["id"] for c in bm25_candidates]]
        )

        ordered_ids = sorted(by_id, key=lambda doc_id: fused_scores.get(doc_id, 0.0), reverse=True)
        return [by_id[doc_id] for doc_id in ordered_ids[:top_k]]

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

    def _build_prompt(self, question: str, context: list[str]) -> tuple[str, str]:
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

        return system_prompt, prompt

    def generate_answer_stream(self, question: str, context: list[str]) -> Iterator[str]:
        """Yield the answer text incrementally as the configured LLM provider generates it."""
        if not self.llm_provider.is_available():
            yield self.generate_simple_answer(question, context)
            return

        system_prompt, prompt = self._build_prompt(question, context)
        yield from self.llm_provider.generate_stream(system_prompt, prompt)

    def generate_answer(self, question: str, context: list[str]) -> str:
        try:
            return "".join(self.generate_answer_stream(question, context))
        except Exception:
            logger.exception("Error generating answer")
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

**Note:** This is an extractive result. Configure an LLM provider (Ollama, OpenAI, or Anthropic) for AI-generated answers."""

    def _build_result_metadata(self, search_results: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute deduplicated sources, confidence, and which retrieval stages were applied."""
        applied_rerank = any(r["rerank_score"] is not None for r in search_results)
        applied_hybrid = any(r["bm25_score"] is not None for r in search_results)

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
                    "similarity": round(r["similarity"], 4) if r["similarity"] is not None else None,
                    "bm25_score": round(r["bm25_score"], 4) if r["bm25_score"] is not None else None,
                    "rerank_score": round(r["rerank_score"], 4) if r["rerank_score"] is not None else None,
                }
            )

        if applied_rerank:
            confidence = sum(r["rerank_score"] for r in search_results) / len(search_results)
        else:
            bm25_scores = [r["bm25_score"] for r in search_results if r["bm25_score"] is not None]
            lo, hi = (min(bm25_scores), max(bm25_scores)) if bm25_scores else (0.0, 0.0)
            span = hi - lo

            def normalized_bm25(score: float) -> float:
                return (score - lo) / span if span > 0 else 1.0

            per_result_scores = [
                r["similarity"]
                if r["similarity"] is not None
                else (normalized_bm25(r["bm25_score"]) if r["bm25_score"] is not None else 0.0)
                for r in search_results
            ]
            confidence = sum(per_result_scores) / len(per_result_scores)

        return {
            "sources": sources,
            "confidence": round(confidence, 4),
            "reranked": applied_rerank,
            "hybrid": applied_hybrid,
        }

    def query(
        self,
        question: str,
        top_k: int = 3,
        use_llm: bool = True,
        use_reranker: bool = True,
        use_hybrid: bool = True,
    ) -> dict[str, Any]:
        try:
            search_results = self.search(question, top_k, use_reranker, use_hybrid)

            if not search_results:
                return {
                    "answer": "No relevant information found in the knowledge base. Please upload some academic papers (PDFs) first.",
                    "sources": [],
                    "confidence": 0.0,
                    "llm_used": False,
                    "reranked": False,
                    "hybrid": False,
                }

            documents = [r["text"] for r in search_results]
            metadata = self._build_result_metadata(search_results)

            llm_used = bool(use_llm and self.llm_provider.is_available())
            if llm_used:
                answer = self.generate_answer(question, documents)
            else:
                answer = self.generate_simple_answer(question, documents)

            return {"answer": answer, "llm_used": llm_used, **metadata}
        except Exception as e:
            logger.exception("Error in query")
            return {
                "answer": f"Error processing query: {e}",
                "sources": [],
                "confidence": 0.0,
                "llm_used": False,
                "reranked": False,
                "hybrid": False,
            }

    def query_stream(
        self,
        question: str,
        top_k: int = 3,
        use_llm: bool = True,
        use_reranker: bool = True,
        use_hybrid: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Yield {"type": ...} events: one "metadata" event, then "token" events, then "done" (or "error")."""
        try:
            search_results = self.search(question, top_k, use_reranker, use_hybrid)

            if not search_results:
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

            documents = [r["text"] for r in search_results]
            metadata = self._build_result_metadata(search_results)
            llm_used = bool(use_llm and self.llm_provider.is_available())

            yield {"type": "metadata", **metadata, "llm_used": llm_used}

            if llm_used:
                streamed_any = False
                try:
                    for chunk in self.generate_answer_stream(question, documents):
                        streamed_any = True
                        yield {"type": "token", "text": chunk}
                except Exception:
                    logger.exception("Error during streaming generation")
                    if streamed_any:
                        yield {"type": "token", "text": "\n\n*(connection to the LLM was interrupted)*"}
                    else:
                        yield {"type": "token", "text": self.generate_simple_answer(question, documents)}
            else:
                yield {"type": "token", "text": self.generate_simple_answer(question, documents)}

            yield {"type": "done"}
        except Exception as e:
            logger.exception("Error in query_stream")
            yield {"type": "error", "message": str(e)}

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
