import { useState } from 'react'
import './DocumentUpload.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

interface Label {
  text: string
  bbox: {
    x: number
    y: number
    width: number
    height: number
  }
  tag: string
}

interface AnalyzeResponse {
  success: boolean
  message: string
  labels: Label[]
  image_path?: string
  label_path?: string
}

function DocumentUpload() {
  const [file, setFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [status, setStatus] = useState<string>('')
  const [result, setResult] = useState<AnalyzeResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [dragActive, setDragActive] = useState(false)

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

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0])
    }
  }

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0])
    }
  }

  const handleFile = (selectedFile: File) => {
    const validExtensions = ['.pdf', '.jpg', '.jpeg', '.png', '.bmp']
    const fileExtension = selectedFile.name.toLowerCase().substring(selectedFile.name.lastIndexOf('.'))
    
    if (!validExtensions.includes(fileExtension)) {
      setError('Invalid file type. Please upload a PDF or image file.')
      return
    }

    setFile(selectedFile)
    setError(null)
    setResult(null)
  }

  const handleUpload = async () => {
    if (!file) {
      setError('Please select a file first')
      return
    }

    setUploading(true)
    setError(null)
    setResult(null)
    setStatus('Uploading file...')

    try {
      console.log('Starting upload...', { fileName: file.name, fileSize: file.size, apiUrl: API_URL })
      
      const formData = new FormData()
      formData.append('file', file)

      // Update status based on file type
      const fileExtension = file.name.toLowerCase().substring(file.name.lastIndexOf('.'))
      if (fileExtension === '.pdf') {
        setStatus('Uploading PDF...')
      } else {
        setStatus('Uploading image...')
      }

      console.log('Sending request to:', `${API_URL}/api/analyze`)
      
      const response = await fetch(`${API_URL}/api/analyze`, {
        method: 'POST',
        body: formData,
      })

      console.log('Response received:', { status: response.status, statusText: response.statusText })

      // Show processing status
      setStatus('Processing with Gemini AI...')
      
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Unknown error' }))
        console.error('Upload failed:', errorData)
        throw new Error(errorData.detail || `Upload failed: ${response.status} ${response.statusText}`)
      }

      const data: AnalyzeResponse = await response.json()
      console.log('Upload successful:', { labelCount: data.labels.length })
      setResult(data)
      setStatus('')
    } catch (err) {
      console.error('Upload error:', err)
      setError(err instanceof Error ? err.message : 'An error occurred during upload')
      setStatus('')
    } finally {
      setUploading(false)
    }
  }

  return (
    <div className="document-upload">
      <div
        className={`upload-area ${dragActive ? 'drag-active' : ''}`}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
      >
        <input
          type="file"
          id="file-input"
          accept=".pdf,.jpg,.jpeg,.png,.bmp"
          onChange={handleFileInput}
          className="file-input"
        />
        <label htmlFor="file-input" className="upload-label">
          {file ? (
            <div>
              <p className="file-name">Selected: {file.name}</p>
              <p className="file-size">{(file.size / 1024 / 1024).toFixed(2)} MB</p>
            </div>
          ) : (
            <div>
              <p>Drag and drop a PDF or image file here</p>
              <p>or click to browse</p>
            </div>
          )}
        </label>
      </div>

      {file && (
        <>
          <button
            onClick={handleUpload}
            disabled={uploading}
            className="upload-button"
          >
            {uploading ? (status || 'Processing...') : 'Upload and Analyze'}
          </button>
          {(uploading || status) && (
            <div className="status-message">
              {status || (uploading ? 'Processing...' : '')}
            </div>
          )}
        </>
      )}

      {error && (
        <div className="error-message">
          {error}
        </div>
      )}

      {result && (
        <div className="result-container">
          <div className="success-message">
            {result.message}
          </div>
          {result.labels.length > 0 && (
            <div className="labels-container">
              <h3>Detected Labels ({result.labels.length})</h3>
              <div className="labels-list">
                {result.labels.map((label, index) => (
                  <div key={index} className="label-item">
                    <span className="label-tag">{label.tag}</span>
                    <span className="label-text">{label.text || '(no text)'}</span>
                    <span className="label-bbox">
                      ({label.bbox.x.toFixed(2)}, {label.bbox.y.toFixed(2)}) 
                      {label.bbox.width.toFixed(2)}×{label.bbox.height.toFixed(2)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default DocumentUpload
