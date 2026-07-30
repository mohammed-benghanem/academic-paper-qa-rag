import { afterEach, describe, expect, it, vi } from 'vitest'
import { getHealth, queryDocuments, streamQuery } from './client'
import { ApiError } from './types'

function mockFetchOnce(body: unknown, init: { ok: boolean; status?: number }) {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue({
      ok: init.ok,
      status: init.status ?? (init.ok ? 200 : 500),
      statusText: 'Error',
      json: () => Promise.resolve(body),
    }),
  )
}

function mockStreamFetchOnce(sseBody: string, init: { ok: boolean; status?: number } = { ok: true }) {
  const bytes = new TextEncoder().encode(sseBody)
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(bytes)
      controller.close()
    },
  })
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue({
      ok: init.ok,
      status: init.status ?? (init.ok ? 200 : 500),
      statusText: 'Error',
      body,
      json: () => Promise.resolve({}),
    }),
  )
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('api client', () => {
  it('returns parsed JSON on success', async () => {
    mockFetchOnce(
      {
        status: 'healthy',
        model_loaded: true,
        db_initialized: true,
        llm_provider: 'ollama',
        llm_available: false,
        llm_model: null,
        reranker_available: false,
        document_count: 0,
      },
      { ok: true },
    )

    const result = await getHealth()
    expect(result.status).toBe('healthy')
  })

  it('throws ApiError with the backend detail message on failure', async () => {
    mockFetchOnce({ detail: 'Only PDF files are supported' }, { ok: false, status: 400 })

    await expect(queryDocuments({ question: 'test' })).rejects.toMatchObject({
      message: 'Only PDF files are supported',
      status: 400,
    })
  })

  it('throws an ApiError with status 0 when the network request fails', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('network down')))

    await expect(getHealth()).rejects.toBeInstanceOf(ApiError)
  })

  it('streamQuery parses SSE frames into typed events', async () => {
    const sse =
      'event: metadata\ndata: {"sources":[{"source":"paper.pdf","similarity":0.5,"bm25_score":null,"rerank_score":0.9}],"confidence":0.9,"reranked":true,"hybrid":true,"llm_used":true}\n\n' +
      'event: token\ndata: {"text":"Hello "}\n\n' +
      'event: token\ndata: {"text":"world"}\n\n' +
      'event: done\ndata: {}\n\n'
    mockStreamFetchOnce(sse)

    const events = []
    for await (const event of streamQuery({ question: 'test' })) {
      events.push(event)
    }

    expect(events).toEqual([
      {
        type: 'metadata',
        sources: [{ source: 'paper.pdf', similarity: 0.5, bm25_score: null, rerank_score: 0.9 }],
        confidence: 0.9,
        reranked: true,
        hybrid: true,
        llm_used: true,
      },
      { type: 'token', text: 'Hello ' },
      { type: 'token', text: 'world' },
      { type: 'done' },
    ])
  })

  it('streamQuery throws ApiError with the backend detail on a failed request', async () => {
    mockFetchOnce({ detail: 'Bad request' }, { ok: false, status: 400 })

    const consume = async () => {
      for await (const _event of streamQuery({ question: 'test' })) {
        // draining the generator until it throws
      }
    }

    await expect(consume()).rejects.toMatchObject({ message: 'Bad request', status: 400 })
  })
})
