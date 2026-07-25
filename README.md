# Academic Paper Q&A System with RAG

## Overview
A Retrieval-Augmented Generation (RAG) system that enables intelligent querying of academic papers using AI. Upload PDF research papers and ask natural language questions to get AI-powered answers with source references.

## Features
- **PDF Processing**: Extract and process academic papers
- **Semantic Search**: Find relevant content using vector embeddings
- **AI Answers**: Get intelligent responses using local LLM (Ollama)
- **Source Tracking**: See which documents provided information
- **Web Interface**: User-friendly Streamlit application

## Tech Stack
- **Backend**: Python, FastAPI, ChromaDB
- **Frontend**: Streamlit
- **AI/ML**: Sentence Transformers, Ollama, RAG Architecture
- **Processing**: PyPDF2, Vector Embeddings

## Installation

### 1. Clone Repository
```bash
git clone <repository-url>
cd academic-rag-system
```
## How to Use

1. **Start the Services**
   ```bash
   # Terminal 1 - Start Ollama
   ollama serve

   # Terminal 2 - Start Backend
   cd backend
   python run.py

   # Terminal 3 - Start Frontend
   cd frontend
   streamlit run app.py



### File Descriptions

**Backend Files:**
- `backend/app/main.py` - FastAPI application with all API endpoints
- `backend/app/rag.py` - RAG system implementation (PDF processing, vector search, LLM integration)
- `backend/app/models.py` - Data models for requests/responses
- `backend/run.py` - Server startup script
- `backend/requirements.txt` - Backend dependencies (FastAPI, ChromaDB, Ollama, etc.)

**Frontend Files:**
- `frontend/app.py` - Streamlit web interface
- `frontend/requirements.txt` - Frontend dependencies (Streamlit, requests)

**Generated Directories:**
- `chroma_db/` - Auto-created vector database storage
- `__pycache__/` - Python cache files (auto-generated)



## Skills Demonstrated

### 🤖 AI & Machine Learning
- **RAG Systems**: End-to-end Retrieval-Augmented Generation implementation
- **Vector Databases**: ChromaDB for semantic search and similarity matching
- **LLM Integration**: Ollama for local language model deployment and management
- **Embedding Models**: Sentence Transformers (all-MiniLM-L6-v2) for text vectorization
- **Prompt Engineering**: Optimized prompts for academic content and research papers
- **Semantic Search**: Cosine similarity-based document retrieval
- **Text Processing**: PDF extraction, chunking, and preprocessing pipelines

### 💻 Backend Development
- **FastAPI**: Modern Python web framework with automatic OpenAPI documentation
- **RESTful APIs**: Clean endpoint design with proper HTTP status codes
- **Async Programming**: Efficient handling of concurrent requests
- **Data Validation**: Pydantic models for request/response validation
- **Error Handling**: Comprehensive exception handling and user-friendly error messages
- **API Documentation**: Auto-generated interactive API docs (Swagger UI)

### 🌐 Frontend Development
- **Streamlit**: Interactive web application framework for data apps
- **User Experience**: Intuitive interface design for academic researchers
- **Real-time Updates**: Live processing feedback and dynamic results display
- **File Handling**: PDF upload with progress indicators
- **State Management**: Session state management for user interactions

### 🏗️ System Architecture
- **Microservices Architecture**: Separate backend API and frontend application
- **RAG Pipeline**: Document ingestion → embedding → storage → retrieval → generation
- **Vector Search**: Semantic similarity-based document retrieval system
- **Local AI Processing**: Privacy-focused local model deployment
- **Modular Design**: Separated concerns with clear component boundaries

### 📊 Data Engineering
- **PDF Processing**: PyPDF2 for text extraction from academic papers
- **Text Chunking**: Smart chunking strategies with overlap preservation
- **Vectorization**: 384-dimensional embeddings for semantic search
- **Data Pipeline**: ETL process for document ingestion and indexing
- **Metadata Management**: Source tracking and document attribution

### 🔧 DevOps & Tools
- **Dependency Management**: Comprehensive requirements specification
- **Local Development**: Environment setup and configuration
- **API Testing**: Endpoint validation and system health checks
- **Version Control**: Git for project management and collaboration
- **Documentation**: Comprehensive README and code documentation

### 🎯 Domain Expertise
- **Academic Research Tools**: Understanding of researcher workflows and needs
- **Natural Language Processing**: Text understanding and generation capabilities
- **Information Retrieval**: Advanced search and relevance ranking
- **AI Ethics**: Local processing for data privacy and security
- **Research Methodology**: Understanding of academic paper structure and content

### 🔄 MLOps Practices
- **Model Management**: Local LLM deployment and version control
- **Pipeline Orchestration**: End-to-end RAG workflow management
- **Performance Monitoring**: Confidence scoring and quality assessment
- **System Health**: Comprehensive monitoring and status endpoints
- **Scalability Considerations**: Vector database performance optimization