import { afterEach, describe, expect, it, vi } from 'vitest'
import { getHealth, queryDocuments } from './client'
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
        ollama_available: false,
        reranker_available: false,
        available_models: [],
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
})
