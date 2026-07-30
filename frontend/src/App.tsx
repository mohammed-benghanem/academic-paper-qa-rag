import { useState } from 'react'
import { queryDocuments } from './api/client'
import { ApiError, type QueryResponse } from './api/types'
import { AnswerCard } from './components/AnswerCard'
import { DocumentPanel } from './components/DocumentPanel'
import { Header } from './components/Header'
import { QueryPanel } from './components/QueryPanel'
import { useDocuments } from './hooks/useDocuments'
import { useHealth } from './hooks/useHealth'
import { useTheme } from './hooks/useTheme'

function App() {
  const { health, error: healthError, refresh: refreshHealth } = useHealth()
  const { documents, isUploading, error: documentsError, upload, remove } = useDocuments()
  const { theme, toggleTheme } = useTheme()

  const [result, setResult] = useState<QueryResponse | null>(null)
  const [isQuerying, setIsQuerying] = useState(false)
  const [queryError, setQueryError] = useState<string | null>(null)
  const [responseTimeMs, setResponseTimeMs] = useState<number | null>(null)

  const handleQuery = async (question: string, topK: number, useLlm: boolean, useReranker: boolean) => {
    setIsQuerying(true)
    setQueryError(null)
    const start = performance.now()
    try {
      const data = await queryDocuments({ question, top_k: topK, use_llm: useLlm, use_reranker: useReranker })
      setResult(data)
      setResponseTimeMs(performance.now() - start)
    } catch (err) {
      setQueryError(err instanceof ApiError ? err.message : 'Something went wrong while querying.')
      setResult(null)
    } finally {
      setIsQuerying(false)
    }
  }

  const handleUpload = async (file: File) => {
    await upload(file)
    await refreshHealth()
  }

  const handleDelete = async (source: string) => {
    await remove(source)
    await refreshHealth()
  }

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950">
      <Header health={health} healthError={healthError} theme={theme} onToggleTheme={toggleTheme} />

      <main className="mx-auto grid max-w-6xl gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[320px_1fr]">
        <div className="lg:order-2">
          <DocumentPanel
            documents={documents}
            isUploading={isUploading}
            error={documentsError}
            onUpload={handleUpload}
            onDelete={handleDelete}
          />
        </div>

        <div className="space-y-6 lg:order-1">
          <QueryPanel
            onSubmit={handleQuery}
            isLoading={isQuerying}
            ollamaAvailable={health?.ollama_available ?? false}
            rerankerAvailable={health?.reranker_available ?? false}
            hasDocuments={documents.length > 0}
          />
          <AnswerCard result={result} isLoading={isQuerying} error={queryError} responseTimeMs={responseTimeMs} />
        </div>
      </main>
    </div>
  )
}

export default App
