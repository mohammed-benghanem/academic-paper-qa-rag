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
      sources: [{ source: 'paper.pdf', similarity: 0.72, rerank_score: 0.91 }],
      confidence: 0.8,
      llm_used: true,
      reranked: true,
    }
    render(<AnswerCard result={result} isLoading={false} error={null} responseTimeMs={1234} />)

    expect(screen.getByText(/qualitative/)).toBeInTheDocument()
    expect(screen.getByText('paper.pdf · 91%')).toBeInTheDocument()
    expect(screen.getByText('AI-generated answer')).toBeInTheDocument()
    expect(screen.getByText('Re-ranked')).toBeInTheDocument()
    expect(screen.getByText('1.2s')).toBeInTheDocument()
  })

  it('labels extractive (non-LLM) results as semantic search', () => {
    const result: QueryResponse = {
      answer: 'Extractive summary.',
      sources: [],
      confidence: 0.4,
      llm_used: false,
      reranked: false,
    }
    render(<AnswerCard result={result} isLoading={false} error={null} responseTimeMs={null} />)
    expect(screen.getByText('Semantic search result')).toBeInTheDocument()
    expect(screen.queryByText('Re-ranked')).not.toBeInTheDocument()
  })
})
