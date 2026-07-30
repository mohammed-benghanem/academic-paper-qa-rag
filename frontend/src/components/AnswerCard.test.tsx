import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { AnswerCard } from './AnswerCard'
import type { QueryResponse } from '../api/types'

describe('AnswerCard', () => {
  it('shows an empty-state prompt when there is no result yet', () => {
    render(<AnswerCard result={null} isLoading={false} error={null} responseTimeMs={null} />)
    expect(screen.getByText(/Ask a question above/)).toBeInTheDocument()
  })

  it('shows a loading indicator while querying', () => {
    render(<AnswerCard result={null} isLoading={true} error={null} responseTimeMs={null} />)
    expect(screen.getByText(/Searching your papers/)).toBeInTheDocument()
  })

  it('shows the error message when the query failed', () => {
    render(<AnswerCard result={null} isLoading={false} error="Backend unreachable" responseTimeMs={null} />)
    expect(screen.getByText('Backend unreachable')).toBeInTheDocument()
  })

  it('renders the answer, sources, and llm badge for a successful result', () => {
    const result: QueryResponse = {
      answer: 'The methodology was **qualitative**.',
      sources: [{ source: 'paper.pdf', similarity: 0.72, bm25_score: null, rerank_score: 0.91 }],
      confidence: 0.8,
      llm_used: true,
      reranked: true,
      hybrid: false,
    }
    render(<AnswerCard result={result} isLoading={false} error={null} responseTimeMs={1234} />)

    expect(screen.getByText(/qualitative/)).toBeInTheDocument()
    expect(screen.getByText('paper.pdf · 91%')).toBeInTheDocument()
    expect(screen.getByText('AI-generated answer')).toBeInTheDocument()
    expect(screen.getByText('Re-ranked')).toBeInTheDocument()
    expect(screen.queryByText('Hybrid')).not.toBeInTheDocument()
    expect(screen.getByText('1.2s')).toBeInTheDocument()
  })

  it('labels extractive (non-LLM) results as semantic search', () => {
    const result: QueryResponse = {
      answer: 'Extractive summary.',
      sources: [],
      confidence: 0.4,
      llm_used: false,
      reranked: false,
      hybrid: false,
    }
    render(<AnswerCard result={result} isLoading={false} error={null} responseTimeMs={null} />)
    expect(screen.getByText('Semantic search result')).toBeInTheDocument()
    expect(screen.queryByText('Re-ranked')).not.toBeInTheDocument()
  })

  it('renders the partial answer as it streams in, with a streaming indicator instead of the full-card spinner', () => {
    const partialResult: QueryResponse = {
      answer: 'The methodology was',
      sources: [{ source: 'paper.pdf', similarity: 0.72, bm25_score: null, rerank_score: 0.91 }],
      confidence: 0.8,
      llm_used: true,
      reranked: true,
      hybrid: false,
    }
    render(<AnswerCard result={partialResult} isLoading={true} error={null} responseTimeMs={null} />)

    expect(screen.queryByText(/Searching your papers/)).not.toBeInTheDocument()
    expect(screen.getByText(/The methodology was/)).toBeInTheDocument()
    expect(screen.getByText('Streaming…')).toBeInTheDocument()
  })

  it('shows a Hybrid badge and a keyword-match chip for a BM25-only source', () => {
    const result: QueryResponse = {
      answer: 'Answer grounded in a keyword hit.',
      sources: [{ source: 'paper.pdf', similarity: null, bm25_score: 4.32, rerank_score: null }],
      confidence: 0.6,
      llm_used: true,
      reranked: false,
      hybrid: true,
    }
    render(<AnswerCard result={result} isLoading={false} error={null} responseTimeMs={500} />)

    expect(screen.getByText('Hybrid')).toBeInTheDocument()
    expect(screen.getByText('paper.pdf · keyword match')).toBeInTheDocument()
  })
})
