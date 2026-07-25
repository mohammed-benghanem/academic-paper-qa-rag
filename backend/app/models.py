
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=3, ge=1, le=20)
    use_llm: bool | None = True


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    confidence: float
    llm_used: bool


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
    ollama_available: bool
    available_models: list[str]
    document_count: int
