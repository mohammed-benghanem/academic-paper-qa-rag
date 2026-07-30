import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { QueryResponse } from '../api/types'
import { ConfidenceBar } from './ConfidenceBar'
import { SearchIcon, SparklesIcon, SpinnerIcon } from './icons'

interface AnswerCardProps {
  result: QueryResponse | null
  isLoading: boolean
  error: string | null
  responseTimeMs: number | null
}

export function AnswerCard({ result, isLoading, error, responseTimeMs }: AnswerCardProps) {
  if (isLoading && !result) {
    return (
      <section className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        <SpinnerIcon className="h-5 w-5 text-indigo-600" />
        Searching your papers and generating an answer…
      </section>
    )
  }

  if (error) {
    return (
      <section className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-900 dark:bg-rose-500/10 dark:text-rose-400">
        {error}
      </section>
    )
  }

  if (!result) {
    return (
      <section className="rounded-xl border border-dashed border-slate-200 bg-white p-8 text-center text-sm text-slate-400 dark:border-slate-800 dark:bg-slate-900">
        Ask a question above to get an answer grounded in your uploaded papers.
      </section>
    )
  }

  return (
    <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ${
              result.llm_used
                ? 'bg-indigo-50 text-indigo-700 dark:bg-indigo-500/10 dark:text-indigo-400'
                : 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'
            }`}
          >
            {result.llm_used ? <SparklesIcon className="h-3.5 w-3.5" /> : <SearchIcon className="h-3.5 w-3.5" />}
            {result.llm_used ? 'AI-generated answer' : 'Semantic search result'}
          </span>
          {result.hybrid && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-700 dark:bg-amber-500/10 dark:text-amber-400">
              Hybrid
            </span>
          )}
          {result.reranked && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-700 dark:bg-emerald-500/10 dark:text-emerald-400">
              Re-ranked
            </span>
          )}
        </div>
        {isLoading ? (
          <span className="inline-flex items-center gap-1.5 text-xs text-slate-400">
            <SpinnerIcon className="h-3 w-3" />
            Streaming…
          </span>
        ) : (
          responseTimeMs !== null && (
            <span className="text-xs text-slate-400">{(responseTimeMs / 1000).toFixed(1)}s</span>
          )
        )}
      </div>

      <div className="prose prose-sm prose-slate max-w-none dark:prose-invert prose-p:leading-relaxed">
        <Markdown remarkPlugins={[remarkGfm]}>{result.answer}</Markdown>
      </div>

      <ConfidenceBar value={result.confidence} />

      {result.sources.length > 0 && (
        <div>
          <p className="mb-1.5 text-xs font-medium text-slate-500 dark:text-slate-400">Sources</p>
          <div className="flex flex-wrap gap-1.5">
            {result.sources.map((source) => {
              const displayScore = source.rerank_score ?? source.similarity
              const tooltipParts: string[] = []
              if (source.similarity !== null) {
                tooltipParts.push(`Vector similarity: ${Math.round(source.similarity * 100)}%`)
              }
              if (source.bm25_score !== null) {
                tooltipParts.push(`BM25 keyword score: ${source.bm25_score.toFixed(2)}`)
              }
              if (source.rerank_score !== null) {
                tooltipParts.push(`Re-ranked relevance: ${Math.round(source.rerank_score * 100)}%`)
              }

              return (
                <span
                  key={source.source}
                  title={tooltipParts.join(' · ')}
                  className="rounded-full border border-slate-200 px-2.5 py-1 text-xs text-slate-600 dark:border-slate-700 dark:text-slate-300"
                >
                  {source.source} · {displayScore !== null ? `${Math.round(displayScore * 100)}%` : 'keyword match'}
                </span>
              )
            })}
          </div>
        </div>
      )}
    </section>
  )
}
