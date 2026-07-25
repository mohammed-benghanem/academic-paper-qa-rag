from pydantic import BaseModel
from typing import List, Optional

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 3
    use_llm: Optional[bool] = True

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: float
    llm_used: bool

class DocumentUpload(BaseModel):
    document_id: str
    status: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    db_initialized: bool
    ollama_available: bool
    available_models: List[str]