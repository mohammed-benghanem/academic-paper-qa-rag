import {
  ApiError,
  type DeleteResponse,
  type DocumentInfo,
  type DocumentUpload,
  type HealthResponse,
  type QueryRequest,
  type QueryResponse,
} from './types'

const API_BASE_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init)
  } catch {
    throw new ApiError('Could not reach the backend. Is it running?', 0)
  }

  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = await response.json()
      detail = body.detail ?? detail
    } catch {
      // response had no JSON body; fall back to statusText
    }
    throw new ApiError(detail, response.status)
  }

  return response.json() as Promise<T>
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/')
}

export function listDocuments(): Promise<DocumentInfo[]> {
  return request<DocumentInfo[]>('/documents')
}

export function uploadDocument(file: File): Promise<DocumentUpload> {
  const formData = new FormData()
  formData.append('file', file)
  return request<DocumentUpload>('/upload', { method: 'POST', body: formData })
}

export function deleteDocument(source: string): Promise<DeleteResponse> {
  return request<DeleteResponse>(`/documents/${encodeURIComponent(source)}`, { method: 'DELETE' })
}

export function queryDocuments(payload: QueryRequest): Promise<QueryResponse> {
  return request<QueryResponse>('/query', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}
