import json
import logging
import uuid
from functools import lru_cache
from urllib.parse import unquote

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from .config import get_settings
from .models import (
    DeleteResponse,
    DocumentInfo,
    DocumentUpload,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from .rag import AcademicRAGSystem
from .security import limiter, verify_api_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

settings = get_settings()

app = FastAPI(
    title=settings.api_title,
    description="RAG system for querying academic papers with Ollama LLM integration",
    version=settings.api_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)


@lru_cache
def get_rag_system() -> AcademicRAGSystem:
    return AcademicRAGSystem(settings)


@app.get("/", response_model=HealthResponse)
async def health_check(rag_system: AcademicRAGSystem = Depends(get_rag_system)):
    """Health check endpoint reporting the status of each subsystem."""
    return HealthResponse(
        status="healthy",
        model_loaded=rag_system.embedding_model is not None,
        db_initialized=rag_system.collection is not None,
        llm_provider=rag_system.settings.llm_provider,
        llm_available=rag_system.llm_provider.is_available(),
        llm_model=rag_system.llm_provider.model_name,
        reranker_available=rag_system.reranker_available,
        document_count=rag_system.get_document_count(),
    )


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
@limiter.limit(settings.rate_limit_query)
async def query_documents(
    request: Request, payload: QueryRequest, rag_system: AcademicRAGSystem = Depends(get_rag_system)
):
    """Query the academic papers database."""
    try:
        result = rag_system.query(
            payload.question, payload.top_k, payload.use_llm, payload.use_reranker, payload.use_hybrid
        )
        return QueryResponse(**result)
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


def _sse_event(event_type: str, payload: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"


@app.post("/query/stream", dependencies=[Depends(verify_api_key)])
@limiter.limit(settings.rate_limit_query)
async def query_documents_stream(
    request: Request, payload: QueryRequest, rag_system: AcademicRAGSystem = Depends(get_rag_system)
):
    """Stream the answer to a question as Server-Sent Events (metadata, token*, done|error)."""

    def event_generator():
        for event in rag_system.query_stream(
            payload.question, payload.top_k, payload.use_llm, payload.use_reranker, payload.use_hybrid
        ):
            event_type = event.pop("type")
            yield _sse_event(event_type, event)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/upload", response_model=DocumentUpload, dependencies=[Depends(verify_api_key)])
@limiter.limit(settings.rate_limit_upload)
async def upload_document(
    request: Request, file: UploadFile = File(...), rag_system: AcademicRAGSystem = Depends(get_rag_system)
):
    """Upload and process an academic paper (PDF)."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    content = await file.read()

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"File exceeds the {settings.max_upload_size_mb}MB upload limit"
        )

    try:
        text = rag_system.extract_text_from_pdf(content)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse PDF: {e}") from e

    if not text.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted from the PDF")

    document_id = str(uuid.uuid4())
    document = {
        "id": document_id,
        "text": text,
        "metadata": {
            "source": file.filename,
            "file_size": len(content),
            "pages": text.count("\f") + 1,
        },
    }

    try:
        chunks_created = rag_system.add_documents([document])
    except Exception as e:
        logger.exception("Failed to index document")
        raise HTTPException(status_code=500, detail=str(e)) from e

    return DocumentUpload(document_id=document_id, status="success", chunks_created=chunks_created)


@app.get("/documents", response_model=list[DocumentInfo], dependencies=[Depends(verify_api_key)])
async def list_documents(rag_system: AcademicRAGSystem = Depends(get_rag_system)):
    """List all uploaded source documents with their chunk counts."""
    return rag_system.list_documents()


@app.delete("/documents/{source}", response_model=DeleteResponse, dependencies=[Depends(verify_api_key)])
async def delete_document(source: str, rag_system: AcademicRAGSystem = Depends(get_rag_system)):
    """Delete all chunks belonging to a source document (matched by original filename)."""
    try:
        decoded_source = unquote(source)
        deleted = rag_system.delete_document(decoded_source)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No document found with source '{source}'")

    return DeleteResponse(source=decoded_source, chunks_deleted=deleted)


@app.get("/documents/count", dependencies=[Depends(verify_api_key)])
async def get_document_count(rag_system: AcademicRAGSystem = Depends(get_rag_system)):
    """Get the count of indexed chunks in the database."""
    return {"document_count": rag_system.get_document_count()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
