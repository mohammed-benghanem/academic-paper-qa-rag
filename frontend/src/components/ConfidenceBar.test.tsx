import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ConfidenceBar } from './ConfidenceBar'

describe('ConfidenceBar', () => {
  it('labels high confidence', () => {
    render(<ConfidenceBar value={0.9} />)
    expect(screen.getByText(/High/)).toBeInTheDocument()
    expect(screen.getByText(/90%/)).toBeInTheDocument()
  })

  it('labels medium confidence', () => {
    render(<ConfidenceBar value={0.5} />)
    expect(screen.getByText(/Medium/)).toBeInTheDocument()
  })

  it('labels low confidence', () => {
    render(<ConfidenceBar value={0.1} />)
    expect(screen.getByText(/Low/)).toBeInTheDocument()
  })

  it('clamps out-of-range values', () => {
    render(<ConfidenceBar value={1.5} />)
    expect(screen.getByText(/100%/)).toBeInTheDocument()
  })
})
