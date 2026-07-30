import {
  ApiError,
  type DeleteResponse,
  type DocumentInfo,
  type DocumentUpload,
  type HealthResponse,
  type QueryRequest,
  type QueryResponse,
  type StreamEvent,
} from './types'

const API_BASE_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'
const API_KEY = import.meta.env.VITE_API_KEY

async function fetchOrThrow(path: string, init?: RequestInit): Promise<Response> {
  const headers = new Headers(init?.headers)
  if (API_KEY) {
    headers.set('X-API-Key', API_KEY)
  }

  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { ...init, headers })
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

  return response
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetchOrThrow(path, init)
  return response.json() as Promise<T>
}

function parseSseFrame(frame: string): StreamEvent | null {
  const lines = frame.split('\n')
  const eventLine = lines.find((line) => line.startsWith('event: '))
  const dataLine = lines.find((line) => line.startsWith('data: '))
  if (!eventLine || !dataLine) return null

  const type = eventLine.slice('event: '.length)
  const data = JSON.parse(dataLine.slice('data: '.length))
  return { type, ...data } as StreamEvent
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

export async function* streamQuery(payload: QueryRequest): AsyncGenerator<StreamEvent> {
  const response = await fetchOrThrow('/query/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

  const reader = response.body!.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    let separatorIndex: number
    while ((separatorIndex = buffer.indexOf('\n\n')) !== -1) {
      const frame = buffer.slice(0, separatorIndex)
      buffer = buffer.slice(separatorIndex + 2)
      const event = parseSseFrame(frame)
      if (event) yield event
    }
  }
}
