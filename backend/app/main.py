import logging
import uuid
from functools import lru_cache
from urllib.parse import unquote

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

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
        ollama_available=rag_system.ollama_available,
        reranker_available=rag_system.reranker_available,
        available_models=rag_system.get_available_models(),
        document_count=rag_system.get_document_count(),
    )


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest, rag_system: AcademicRAGSystem = Depends(get_rag_system)):
    """Query the academic papers database."""
    try:
        result = rag_system.query(request.question, request.top_k, request.use_llm, request.use_reranker)
        return QueryResponse(**result)
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/upload", response_model=DocumentUpload)
async def upload_document(
    file: UploadFile = File(...), rag_system: AcademicRAGSystem = Depends(get_rag_system)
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


@app.get("/documents", response_model=list[DocumentInfo])
async def list_documents(rag_system: AcademicRAGSystem = Depends(get_rag_system)):
    """List all uploaded source documents with their chunk counts."""
    return rag_system.list_documents()


@app.delete("/documents/{source}", response_model=DeleteResponse)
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


@app.get("/documents/count")
async def get_document_count(rag_system: AcademicRAGSystem = Depends(get_rag_system)):
    """Get the count of indexed chunks in the database."""
    return {"document_count": rag_system.get_document_count()}


@app.get("/models")
async def get_available_models(rag_system: AcademicRAGSystem = Depends(get_rag_system)):
    """Get the list of available Ollama models."""
    return {"models": rag_system.get_available_models()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
