
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=3, ge=1, le=20)
    use_llm: bool | None = True
    use_reranker: bool | None = True
    use_hybrid: bool | None = True


class SourceInfo(BaseModel):
    source: str
    similarity: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    confidence: float
    llm_used: bool
    reranked: bool
    hybrid: bool


class DocumentUpload(BaseModel):
    document_id: str
    status: str
    chunks_created: int


class DocumentInfo(BaseModel):
    source: str
    chunk_count: int
    file_size: int | None = None
    pages: int | None = None


class DeleteResponse(BaseModel):
    source: str
    chunks_deleted: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    db_initialized: bool
    llm_provider: str
    llm_available: bool
    llm_model: str | None
    reranker_available: bool
    document_count: int
