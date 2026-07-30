import { providerDisplayName, type HealthResponse } from '../api/types'
import { MoonIcon, SunIcon } from './icons'

interface HeaderProps {
  health: HealthResponse | null
  healthError: string | null
  theme: 'light' | 'dark'
  onToggleTheme: () => void
}

function StatusPill({ ok, label }: { ok: boolean; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
      <span className={`h-1.5 w-1.5 rounded-full ${ok ? 'bg-emerald-500' : 'bg-rose-500'}`} />
      {label}
    </span>
  )
}

export function Header({ health, healthError, theme, onToggleTheme }: HeaderProps) {
  const backendUp = health !== null && !healthError

  return (
    <header className="border-b border-slate-200 bg-white/80 backdrop-blur dark:border-slate-800 dark:bg-slate-900/80">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} className="h-5 w-5">
              <path d="M4 19.5A2.5 2.5 0 016.5 17H20M4 19.5A2.5 2.5 0 006.5 22H20V4a2 2 0 00-2-2H6.5A2.5 2.5 0 004 4.5v15z" />
            </svg>
          </div>
          <div>
            <h1 className="text-base font-semibold text-slate-900 dark:text-white">Academic Paper Q&A</h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Local RAG over your PDFs, powered by a pluggable LLM backend
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <StatusPill ok={backendUp} label={backendUp ? 'Backend online' : 'Backend offline'} />
          {backendUp && (
            <StatusPill
              ok={health?.llm_available ?? false}
              label={
                health?.llm_available
                  ? (health.llm_model ?? providerDisplayName(health.llm_provider))
                  : `${providerDisplayName(health?.llm_provider ?? 'LLM')} offline`
              }
            />
          )}
          {backendUp && (
            <StatusPill
              ok={health?.reranker_available ?? false}
              label={health?.reranker_available ? 'Re-ranker ready' : 'Re-ranker offline'}
            />
          )}
          {backendUp && (
            <span className="hidden rounded-full border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 sm:inline dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
              {health!.document_count} chunk{health!.document_count === 1 ? '' : 's'} indexed
            </span>
          )}
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label="Toggle color theme"
            className="rounded-lg border border-slate-200 p-2 text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            {theme === 'dark' ? <SunIcon className="h-4 w-4" /> : <MoonIcon className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </header>
  )
}
