// Mirrors backend/app/models.py — keep in sync with the FastAPI Pydantic schemas.

export interface HealthResponse {
  status: string
  model_loaded: boolean
  db_initialized: boolean
  ollama_available: boolean
  available_models: string[]
  document_count: number
}

export interface QueryRequest {
  question: string
  top_k?: number
  use_llm?: boolean
}

export interface QueryResponse {
  answer: string
  sources: string[]
  confidence: number
  llm_used: boolean
}

export interface DocumentUpload {
  document_id: string
  status: string
  chunks_created: number
}

export interface DocumentInfo {
  source: string
  chunk_count: number
  file_size?: number | null
  pages?: number | null
}

export interface DeleteResponse {
  source: string
  chunks_deleted: number
}

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}
