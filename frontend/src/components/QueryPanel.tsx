import { useState } from 'react'
import { SendIcon, SpinnerIcon } from './icons'

const SAMPLE_QUESTIONS = [
  'What is the research methodology used?',
  'What are the main findings or conclusions?',
  'What datasets were used in this study?',
  'What are the limitations mentioned?',
  'Summarize the key contributions',
]

interface QueryPanelProps {
  onSubmit: (question: string, topK: number, useLlm: boolean, useReranker: boolean, useHybrid: boolean) => void
  isLoading: boolean
  llmAvailable: boolean
  llmProviderName: string
  rerankerAvailable: boolean
  hasDocuments: boolean
}

export function QueryPanel({
  onSubmit,
  isLoading,
  llmAvailable,
  llmProviderName,
  rerankerAvailable,
  hasDocuments,
}: QueryPanelProps) {
  const [question, setQuestion] = useState('')
  const [topK, setTopK] = useState(3)
  const [useLlm, setUseLlm] = useState(true)
  const [useReranker, setUseReranker] = useState(true)
  const [useHybrid, setUseHybrid] = useState(true)

  const submit = () => {
    if (!question.trim() || isLoading) return
    onSubmit(question.trim(), topK, useLlm, useReranker, useHybrid)
  }

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <label htmlFor="question" className="text-sm font-semibold text-slate-900 dark:text-white">
        Ask a question
      </label>
      <textarea
        id="question"
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) submit()
        }}
        placeholder="e.g. What methodology was used in this study?"
        rows={3}
        className="mt-2 w-full resize-none rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none focus:ring-1 focus:ring-indigo-500 dark:border-slate-700 dark:bg-slate-800 dark:text-white dark:focus:bg-slate-900"
      />

      <div className="mt-2 flex flex-wrap gap-1.5">
        {SAMPLE_QUESTIONS.map((q) => (
          <button
            key={q}
            type="button"
            onClick={() => setQuestion(q)}
            className="rounded-full border border-slate-200 px-2.5 py-1 text-xs text-slate-600 transition hover:border-indigo-300 hover:text-indigo-600 dark:border-slate-700 dark:text-slate-300 dark:hover:border-indigo-500 dark:hover:text-indigo-400"
          >
            {q}
          </button>
        ))}
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-4">
          <label className="flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-slate-300">
            Sources
            <input
              type="range"
              min={1}
              max={10}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="accent-indigo-600"
            />
            <span className="w-4 text-center tabular-nums">{topK}</span>
          </label>

          <label className="flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-slate-300">
            <input
              type="checkbox"
              checked={useLlm}
              disabled={!llmAvailable}
              onChange={(e) => setUseLlm(e.target.checked)}
              className="rounded accent-indigo-600"
            />
            Use AI answer {!llmAvailable && `(${llmProviderName} offline)`}
          </label>

          <label className="flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-slate-300">
            <input
              type="checkbox"
              checked={useReranker}
              disabled={!rerankerAvailable}
              onChange={(e) => setUseReranker(e.target.checked)}
              className="rounded accent-indigo-600"
            />
            Re-rank results {!rerankerAvailable && '(unavailable)'}
          </label>

          <label className="flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-slate-300">
            <input
              type="checkbox"
              checked={useHybrid}
              onChange={(e) => setUseHybrid(e.target.checked)}
              className="rounded accent-indigo-600"
            />
            Hybrid search (BM25 + vector)
          </label>
        </div>

        <button
          type="button"
          onClick={submit}
          disabled={isLoading || !question.trim() || !hasDocuments}
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isLoading ? <SpinnerIcon className="h-4 w-4" /> : <SendIcon className="h-4 w-4" />}
          Ask
        </button>
      </div>
      {!hasDocuments && <p className="mt-2 text-xs text-slate-400">Upload a paper before asking a question.</p>}
    </section>
  )
}
