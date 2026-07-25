from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import uuid
from typing import List

from .models import QueryRequest, QueryResponse, DocumentUpload, HealthResponse
from .rag import AcademicRAGSystem

# Initialize FastAPI app
app = FastAPI(
    title="Academic Paper Q&A API",
    description="RAG system for querying academic papers with Ollama LLM integration",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system
rag_system = AcademicRAGSystem()

@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=rag_system.embedding_model is not None,
        db_initialized=rag_system.collection is not None,
        ollama_available=rag_system.ollama_available,
        available_models=rag_system.get_available_models()
    )

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query the academic papers database"""
    try:
        result = rag_system.query(request.question, request.top_k, request.use_llm)
        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            confidence=result["confidence"],
            llm_used=result["llm_used"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload", response_model=DocumentUpload)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process an academic paper (PDF)"""
    try:
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
        # Read file content
        content = await file.read()
        
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        
        # Extract text from PDF
        text = rag_system.extract_text_from_pdf(content)
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="No text could be extracted from the PDF")
        
        # Create document
        document_id = str(uuid.uuid4())
        document = {
            "id": document_id,
            "text": text,
            "metadata": {
                "source": file.filename,
                "file_size": len(content),
                "pages": text.count('\f') + 1
            }
        }
        
        # Add to vector database
        rag_system.add_documents([document])
        
        return DocumentUpload(
            document_id=document_id,
            status="success"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/count")
async def get_document_count():
    """Get count of documents in the database"""
    try:
        count = rag_system.get_document_count()
        return {"document_count": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models")
async def get_available_models():
    """Get list of available Ollama models"""
    try:
        models = rag_system.get_available_models()
        return {"models": models}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# This allows running the app directly with: python app/main.py
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)