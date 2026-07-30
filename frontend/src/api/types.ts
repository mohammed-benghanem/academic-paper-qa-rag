// Mirrors backend/app/models.py — keep in sync with the FastAPI Pydantic schemas.

export interface HealthResponse {
  status: string
  model_loaded: boolean
  db_initialized: boolean
  llm_provider: string
  llm_available: boolean
  llm_model: string | null
  reranker_available: boolean
  document_count: number
}

export interface QueryRequest {
  question: string
  top_k?: number
  use_llm?: boolean
  use_reranker?: boolean
  use_hybrid?: boolean
}

export interface SourceInfo {
  source: string
  similarity: number | null
  bm25_score: number | null
  rerank_score: number | null
}

export interface QueryResponse {
  answer: string
  sources: SourceInfo[]
  confidence: number
  llm_used: boolean
  reranked: boolean
  hybrid: boolean
}

export type StreamEvent =
  | {
      type: 'metadata'
      sources: SourceInfo[]
      confidence: number
      reranked: boolean
      hybrid: boolean
      llm_used: boolean
    }
  | { type: 'token'; text: string }
  | { type: 'done' }
  | { type: 'error'; message: string }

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

const PROVIDER_DISPLAY_NAMES: Record<string, string> = {
  ollama: 'Ollama',
  openai: 'OpenAI',
  anthropic: 'Anthropic',
}

export function providerDisplayName(provider: string): string {
  return PROVIDER_DISPLAY_NAMES[provider] ?? provider
}

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}
