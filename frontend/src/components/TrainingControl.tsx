import { useState, useEffect } from 'react'
import { useWebSocket } from '../hooks/useWebSocket'
import './TrainingControl.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const WS_URL = API_URL.replace('http://', 'ws://').replace('https://', 'wss://')

interface TrainingMetrics {
  epoch: number
  step: number
  loss: number
  learning_rate?: number
}

function TrainingControl() {
  const [learningRate, setLearningRate] = useState(5e-5)
  const [batchSize, setBatchSize] = useState(4)
  const [epochs, setEpochs] = useState(3)
  const [warmupSteps, setWarmupSteps] = useState(100)
  const [trainingId, setTrainingId] = useState<string | null>(null)
  const [isTraining, setIsTraining] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [metrics, setMetrics] = useState<TrainingMetrics[]>([])
  const [trainingStatus, setTrainingStatus] = useState<string>('idle')

  // WebSocket connection for metrics
  const wsUrl = trainingId
    ? `${WS_URL}/api/train/metrics/${trainingId}`
    : null

  const { lastMessage, isConnected } = useWebSocket(wsUrl || '', {
    reconnect: false,
    onMessage: (data: any) => {
      if (data.error) {
        setError(data.error)
        return
      }
      
      if (data.status) {
        setTrainingStatus(data.status)
        if (data.status !== 'running') {
          setIsTraining(false)
        }
        return
      }

      // Add metric to history
      const metric: TrainingMetrics = {
        epoch: data.epoch || 0,
        step: data.step || 0,
        loss: data.loss || 0,
        learning_rate: data.learning_rate,
      }
      setMetrics((prev) => [...prev, metric])
    },
  })

  const handleStartTraining = async () => {
    setError(null)
    setMetrics([])
    setTrainingStatus('starting')

    try {
      const response = await fetch(`${API_URL}/api/train/start`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          learning_rate: learningRate,
          batch_size: batchSize,
          epochs: epochs,
          warmup_steps: warmupSteps,
        }),
      })

      if (!response.ok) {
        const errorData = await response.json()
        throw new Error(errorData.detail || 'Failed to start training')
      }

      const data = await response.json()
      setTrainingId(data.training_id)
      setIsTraining(true)
      setTrainingStatus('running')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred')
      setTrainingStatus('idle')
    }
  }

  const handleStopTraining = async () => {
    if (!trainingId) return

    try {
      const response = await fetch(`${API_URL}/api/train/stop/${trainingId}`, {
        method: 'POST',
      })

      if (!response.ok) {
        throw new Error('Failed to stop training')
      }

      setIsTraining(false)
      setTrainingStatus('stopped')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred')
    }
  }

  const latestMetric = metrics.length > 0 ? metrics[metrics.length - 1] : null

  return (
    <div className="training-control">
      <div className="training-form">
        <h3>Training Configuration</h3>
        <div className="form-grid">
          <div className="form-field">
            <label htmlFor="learning-rate">Learning Rate</label>
            <input
              id="learning-rate"
              type="number"
              step="0.00001"
              value={learningRate}
              onChange={(e) => setLearningRate(parseFloat(e.target.value))}
              disabled={isTraining}
            />
          </div>

          <div className="form-field">
            <label htmlFor="batch-size">Batch Size</label>
            <input
              id="batch-size"
              type="number"
              value={batchSize}
              onChange={(e) => setBatchSize(parseInt(e.target.value))}
              disabled={isTraining}
              min="1"
            />
          </div>

          <div className="form-field">
            <label htmlFor="epochs">Epochs</label>
            <input
              id="epochs"
              type="number"
              value={epochs}
              onChange={(e) => setEpochs(parseInt(e.target.value))}
              disabled={isTraining}
              min="1"
            />
          </div>

          <div className="form-field">
            <label htmlFor="warmup-steps">Warmup Steps</label>
            <input
              id="warmup-steps"
              type="number"
              value={warmupSteps}
              onChange={(e) => setWarmupSteps(parseInt(e.target.value))}
              disabled={isTraining}
              min="0"
            />
          </div>
        </div>

        <div className="form-actions">
          <button
            onClick={handleStartTraining}
            disabled={isTraining}
            className="start-button"
          >
            Start Training
          </button>
          {isTraining && (
            <button
              onClick={handleStopTraining}
              className="stop-button"
            >
              Stop Training
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="error-message">
          {error}
        </div>
      )}

      {isTraining && (
        <div className="training-status">
          <div className="status-header">
            <h3>Training Status</h3>
            <span className={`status-badge ${trainingStatus}`}>
              {trainingStatus.toUpperCase()}
            </span>
            <span className={`connection-indicator ${isConnected ? 'connected' : 'disconnected'}`}>
              {isConnected ? '●' : '○'} Metrics
            </span>
          </div>

          {latestMetric && (
            <div className="current-metrics">
              <div className="metric-item">
                <span className="metric-label">Epoch:</span>
                <span className="metric-value">{latestMetric.epoch.toFixed(2)}</span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Step:</span>
                <span className="metric-value">{latestMetric.step}</span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Loss:</span>
                <span className="metric-value">{latestMetric.loss.toFixed(4)}</span>
              </div>
              {latestMetric.learning_rate !== undefined && (
                <div className="metric-item">
                  <span className="metric-label">Learning Rate:</span>
                  <span className="metric-value">{latestMetric.learning_rate.toFixed(6)}</span>
                </div>
              )}
            </div>
          )}

          {metrics.length > 0 && (
            <div className="metrics-chart">
              <h4>Loss Over Time</h4>
              <div className="chart-container">
                {metrics.map((metric, index) => (
                  <div
                    key={index}
                    className="chart-bar"
                    style={{
                      height: `${Math.min(100, (metric.loss / (metrics[0]?.loss || 1)) * 100)}%`,
                    }}
                    title={`Step ${metric.step}: Loss ${metric.loss.toFixed(4)}`}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default TrainingControl
