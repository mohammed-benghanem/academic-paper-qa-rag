import { useCallback, useEffect, useState } from 'react'
import { deleteDocument, listDocuments, uploadDocument } from '../api/client'
import type { DocumentInfo } from '../api/types'

export function useDocuments() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [isUploading, setIsUploading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const data = await listDocuments()
      setDocuments(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load documents')
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const upload = useCallback(
    async (file: File) => {
      setIsUploading(true)
      setError(null)
      try {
        const result = await uploadDocument(file)
        await refresh()
        return result
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Upload failed')
        throw err
      } finally {
        setIsUploading(false)
      }
    },
    [refresh],
  )

  const remove = useCallback(
    async (source: string) => {
      setError(null)
      try {
        await deleteDocument(source)
        await refresh()
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Delete failed')
        throw err
      }
    },
    [refresh],
  )

  return { documents, isUploading, error, upload, remove, refresh }
}
