import { useState, useEffect, useRef, useCallback } from 'react'
import './BatchUpload.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

interface BatchJob {
  job_id: string
  filename: string
  status: 'pending' | 'processing' | 'completed' | 'failed' | 'cancelled'
  progress_pct: number
  error: string | null
  labels_count: number
  duration_sec: number | null
}

interface Batch {
  batch_id: string
  status: 'pending' | 'processing' | 'completed' | 'failed' | 'cancelled'
  total_jobs: number
  completed_jobs: number
  successful_jobs: number
  failed_jobs: number
  progress_pct: number
  current_job_index: number
  jobs: BatchJob[]
}

interface QueuedFile {
  file: File
  id: string
}

function BatchUpload() {
  const [queuedFiles, setQueuedFiles] = useState<QueuedFile[]>([])
  const [batch, setBatch] = useState<Batch | null>(null)
  const [uploading, setUploading] = useState(false)
  const [processing, setProcessing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [dragActive, setDragActive] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)

  // Cleanup WebSocket on unmount
  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close()
      }
    }
  }, [])

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true)
    } else if (e.type === 'dragleave') {
      setDragActive(false)
    }
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)

    if (e.dataTransfer.files) {
      handleFiles(Array.from(e.dataTransfer.files))
    }
  }

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      handleFiles(Array.from(e.target.files))
    }
    // Reset input so same files can be selected again
    e.target.value = ''
  }

  const handleFiles = (files: File[]) => {
    const validExtensions = ['.pdf', '.jpg', '.jpeg', '.png', '.bmp']
    const validFiles: QueuedFile[] = []
    const invalidFiles: string[] = []

    files.forEach(file => {
      const ext = file.name.toLowerCase().substring(file.name.lastIndexOf('.'))
      if (validExtensions.includes(ext)) {
        validFiles.push({
          file,
          id: crypto.randomUUID()
        })
      } else {
        invalidFiles.push(file.name)
      }
    })

    if (invalidFiles.length > 0) {
      setError(`Invalid files skipped: ${invalidFiles.join(', ')}`)
    } else {
      setError(null)
    }

    if (validFiles.length > 0) {
      setQueuedFiles(prev => [...prev, ...validFiles])
    }
  }

  const removeFile = (id: string) => {
    setQueuedFiles(prev => prev.filter(f => f.id !== id))
  }

  const clearQueue = () => {
    setQueuedFiles([])
    setBatch(null)
    setError(null)
  }

  const connectWebSocket = useCallback((batchId: string) => {
    const wsUrl = API_URL.replace('http', 'ws')
    const ws = new WebSocket(`${wsUrl}/api/batch/${batchId}/ws`)

    ws.onopen = () => {
      console.log('Batch WebSocket connected')
    }

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data)
      console.log('Batch event:', data)

      if (data.type === 'connected' && data.batch) {
        setBatch(data.batch)
      } else if (data.type === 'job_started' || data.type === 'job_progress' ||
                 data.type === 'job_completed' || data.type === 'job_failed') {
        // Update batch status
        setBatch(prev => {
          if (!prev) return prev
          const jobs = [...prev.jobs]
          const jobIndex = jobs.findIndex(j => j.job_id === data.job_id)
          if (jobIndex >= 0) {
            jobs[jobIndex] = {
              ...jobs[jobIndex],
              status: data.type === 'job_completed' ? 'completed' :
                      data.type === 'job_failed' ? 'failed' : 'processing',
              progress_pct: data.progress_pct ?? jobs[jobIndex].progress_pct,
              labels_count: data.labels_count ?? jobs[jobIndex].labels_count,
              error: data.error ?? jobs[jobIndex].error,
              duration_sec: data.duration_sec ?? jobs[jobIndex].duration_sec
            }
          }
          return {
            ...prev,
            jobs,
            progress_pct: data.batch_progress_pct ?? prev.progress_pct,
            current_job_index: data.job_index ?? prev.current_job_index,
            completed_jobs: jobs.filter(j => j.status === 'completed' || j.status === 'failed').length,
            successful_jobs: jobs.filter(j => j.status === 'completed').length,
            failed_jobs: jobs.filter(j => j.status === 'failed').length
          }
        })
      } else if (data.type === 'batch_completed' || data.type === 'batch_cancelled') {
        setBatch(prev => prev ? { ...prev, status: data.type === 'batch_completed' ? 'completed' : 'cancelled' } : prev)
        setProcessing(false)
        ws.close()
      }
    }

    ws.onerror = (err) => {
      console.error('WebSocket error:', err)
    }

    ws.onclose = () => {
      console.log('Batch WebSocket closed')
    }

    wsRef.current = ws
  }, [])

  const startBatch = async () => {
    if (queuedFiles.length === 0) {
      setError('No files in queue')
      return
    }

    setUploading(true)
    setError(null)

    try {
      // Upload files
      const formData = new FormData()
      queuedFiles.forEach(qf => {
        formData.append('files', qf.file)
      })

      const uploadRes = await fetch(`${API_URL}/api/batch/upload`, {
        method: 'POST',
        body: formData
      })

      if (!uploadRes.ok) {
        const errData = await uploadRes.json().catch(() => ({ detail: 'Upload failed' }))
        throw new Error(errData.detail || 'Upload failed')
      }

      const uploadData = await uploadRes.json()
      const batchId = uploadData.batch_id

      // Start processing
      const startRes = await fetch(`${API_URL}/api/batch/${batchId}/start`, {
        method: 'POST'
      })

      if (!startRes.ok) {
        throw new Error('Failed to start batch processing')
      }

      setUploading(false)
      setProcessing(true)

      // Connect WebSocket for progress
      connectWebSocket(batchId)

      // Clear queue after upload
      setQueuedFiles([])

    } catch (err) {
      console.error('Batch error:', err)
      setError(err instanceof Error ? err.message : 'An error occurred')
      setUploading(false)
    }
  }

  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'completed': return '✓'
      case 'failed': return '✗'
      case 'processing': return '◌'
      case 'pending': return '○'
      default: return '○'
    }
  }

  const getStatusClass = (status: string) => {
    switch (status) {
      case 'completed': return 'status-success'
      case 'failed': return 'status-error'
      case 'processing': return 'status-processing'
      default: return 'status-pending'
    }
  }

  const formatDuration = (seconds: number | null) => {
    if (seconds === null) return ''
    if (seconds < 60) return `${seconds.toFixed(1)}s`
    const mins = Math.floor(seconds / 60)
    const secs = seconds % 60
    return `${mins}m ${secs.toFixed(0)}s`
  }

  return (
    <div className="batch-upload">
      {/* File Drop Zone */}
      <div
        className={`batch-drop-zone ${dragActive ? 'drag-active' : ''}`}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
      >
        <input
          type="file"
          id="batch-file-input"
          accept=".pdf,.jpg,.jpeg,.png,.bmp"
          multiple
          onChange={handleFileInput}
          className="file-input"
          disabled={processing}
        />
        <label htmlFor="batch-file-input" className="batch-drop-label">
          <div className="drop-icon">+</div>
          <p>Drop multiple files here</p>
          <p className="drop-hint">or click to browse (PDF, JPG, PNG, BMP)</p>
        </label>
      </div>

      {/* Queue List */}
      {queuedFiles.length > 0 && (
        <div className="batch-queue">
          <div className="queue-header">
            <h4>Files to Process ({queuedFiles.length})</h4>
            <button className="clear-btn" onClick={clearQueue} disabled={uploading || processing}>
              Clear All
            </button>
          </div>
          <div className="queue-list">
            {queuedFiles.map(qf => (
              <div key={qf.id} className="queue-item">
                <span className="queue-filename">{qf.file.name}</span>
                <span className="queue-size">{(qf.file.size / 1024 / 1024).toFixed(2)} MB</span>
                <button
                  className="remove-btn"
                  onClick={() => removeFile(qf.id)}
                  disabled={uploading || processing}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
          <button
            className="start-batch-btn"
            onClick={startBatch}
            disabled={uploading || processing || queuedFiles.length === 0}
          >
            {uploading ? 'Uploading...' : `Start Batch Analysis (${queuedFiles.length} files)`}
          </button>
        </div>
      )}

      {/* Error Display */}
      {error && (
        <div className="batch-error">
          {error}
        </div>
      )}

      {/* Batch Progress */}
      {batch && (
        <div className="batch-progress">
          <div className="batch-header">
            <h4>Batch Progress</h4>
            <span className={`batch-status ${getStatusClass(batch.status)}`}>
              {batch.status.toUpperCase()}
            </span>
          </div>

          {/* Overall Progress Bar */}
          <div className="overall-progress">
            <div className="progress-bar">
              <div
                className="progress-fill"
                style={{ width: `${batch.progress_pct}%` }}
              />
            </div>
            <div className="progress-stats">
              <span>{batch.completed_jobs} / {batch.total_jobs} completed</span>
              <span>{batch.progress_pct.toFixed(1)}%</span>
            </div>
          </div>

          {/* Job List */}
          <div className="jobs-list">
            {batch.jobs.map((job, idx) => (
              <div key={job.job_id} className={`job-item ${getStatusClass(job.status)}`}>
                <span className="job-index">{idx + 1}</span>
                <span className={`job-status-icon ${getStatusClass(job.status)}`}>
                  {getStatusIcon(job.status)}
                </span>
                <span className="job-filename">{job.filename}</span>
                {job.status === 'processing' && (
                  <span className="job-progress">{job.progress_pct}%</span>
                )}
                {job.status === 'completed' && (
                  <>
                    <span className="job-labels">{job.labels_count} labels</span>
                    <span className="job-duration">{formatDuration(job.duration_sec)}</span>
                  </>
                )}
                {job.status === 'failed' && job.error && (
                  <span className="job-error" title={job.error}>Error</span>
                )}
              </div>
            ))}
          </div>

          {/* Summary when complete */}
          {batch.status === 'completed' && (
            <div className="batch-summary">
              <div className="summary-stat success">
                <span className="stat-value">{batch.successful_jobs}</span>
                <span className="stat-label">Successful</span>
              </div>
              {batch.failed_jobs > 0 && (
                <div className="summary-stat error">
                  <span className="stat-value">{batch.failed_jobs}</span>
                  <span className="stat-label">Failed</span>
                </div>
              )}
              <div className="summary-stat">
                <span className="stat-value">{batch.total_jobs}</span>
                <span className="stat-label">Total</span>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default BatchUpload
