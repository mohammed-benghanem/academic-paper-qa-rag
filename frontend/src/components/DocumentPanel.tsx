import { useRef, useState } from 'react'
import type { DocumentInfo } from '../api/types'
import { DocumentIcon, SpinnerIcon, TrashIcon, UploadIcon } from './icons'

interface DocumentPanelProps {
  documents: DocumentInfo[]
  isUploading: boolean
  error: string | null
  onUpload: (file: File) => Promise<unknown>
  onDelete: (source: string) => Promise<unknown>
}

function formatBytes(bytes?: number | null): string {
  if (!bytes) return ''
  if (bytes < 1024) return `${bytes} B`
  return `${(bytes / 1024).toFixed(0)} KB`
}

export function DocumentPanel({ documents, isUploading, error, onUpload, onDelete }: DocumentPanelProps) {
  const [isDragging, setIsDragging] = useState(false)
  const [deletingSource, setDeletingSource] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const handleFiles = (files: FileList | null) => {
    const file = files?.[0]
    if (!file) return
    void onUpload(file)
  }

  const handleDelete = async (source: string) => {
    setDeletingSource(source)
    try {
      await onDelete(source)
    } finally {
      setDeletingSource(null)
    }
  }

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Papers</h2>

      <label
        htmlFor="pdf-upload"
        onDragOver={(e) => {
          e.preventDefault()
          setIsDragging(true)
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setIsDragging(false)
          handleFiles(e.dataTransfer.files)
        }}
        className={`mt-3 flex cursor-pointer flex-col items-center gap-1.5 rounded-lg border-2 border-dashed px-3 py-6 text-center transition-colors ${
          isDragging
            ? 'border-indigo-500 bg-indigo-50 dark:bg-indigo-500/10'
            : 'border-slate-300 hover:border-indigo-400 hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800'
        }`}
      >
        {isUploading ? (
          <SpinnerIcon className="h-5 w-5 text-indigo-600" />
        ) : (
          <UploadIcon className="h-5 w-5 text-slate-400" />
        )}
        <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
          {isUploading ? 'Processing…' : 'Drop a PDF or click to upload'}
        </span>
        <input
          ref={fileInputRef}
          id="pdf-upload"
          type="file"
          accept="application/pdf"
          className="sr-only"
          disabled={isUploading}
          onChange={(e) => {
            handleFiles(e.target.files)
            e.target.value = ''
          }}
        />
      </label>

      {error && <p className="mt-2 text-xs text-rose-600 dark:text-rose-400">{error}</p>}

      <ul className="mt-3 space-y-1.5">
        {documents.length === 0 && (
          <li className="rounded-lg bg-slate-50 px-3 py-4 text-center text-xs text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
            No papers uploaded yet.
          </li>
        )}
        {documents.map((doc) => (
          <li
            key={doc.source}
            className="flex items-center gap-2 rounded-lg border border-slate-100 px-3 py-2 dark:border-slate-800"
          >
            <DocumentIcon className="h-4 w-4 shrink-0 text-slate-400" />
            <div className="min-w-0 flex-1">
              <p className="truncate text-xs font-medium text-slate-700 dark:text-slate-200" title={doc.source}>
                {doc.source}
              </p>
              <p className="text-[11px] text-slate-400">
                {doc.chunk_count} chunk{doc.chunk_count === 1 ? '' : 's'}
                {doc.file_size ? ` · ${formatBytes(doc.file_size)}` : ''}
              </p>
            </div>
            <button
              type="button"
              aria-label={`Delete ${doc.source}`}
              onClick={() => handleDelete(doc.source)}
              disabled={deletingSource === doc.source}
              className="shrink-0 rounded-md p-1.5 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600 disabled:opacity-50 dark:hover:bg-rose-500/10"
            >
              {deletingSource === doc.source ? <SpinnerIcon className="h-4 w-4" /> : <TrashIcon className="h-4 w-4" />}
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
