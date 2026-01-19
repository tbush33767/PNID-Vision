import { useWebSocket } from '../hooks/useWebSocket'
import { useEffect, useState } from 'react'
import './GpuStatus.css'

interface GPUTelemetry {
  gpu_id: number
  name: string
  load_pct: number
  memory_used_mb: number
  memory_total_mb: number
  temp_c: number
  power_watts: number
  power_limit_watts?: number
}

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const WS_URL = API_URL.replace('http://', 'ws://').replace('https://', 'wss://')

// Icon components
const GpuLoadIcon = () => (
  <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
    <path d="M2 10L5 7L9 11L15 5L18 8" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
    <path d="M2 14L5 11L9 15L15 9L18 12" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
  </svg>
)

const VramIcon = () => (
  <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
    <rect x="3" y="3" width="14" height="2" rx="1" fill="currentColor"/>
    <rect x="3" y="7" width="14" height="2" rx="1" fill="currentColor"/>
    <rect x="3" y="11" width="14" height="2" rx="1" fill="currentColor"/>
    <rect x="3" y="15" width="14" height="2" rx="1" fill="currentColor"/>
  </svg>
)

const TempIcon = () => (
  <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
    <path d="M10 2V6M10 6V10M10 10V14M10 14V18" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/>
    <circle cx="10" cy="10" r="8" stroke="currentColor" strokeWidth="2" fill="none"/>
  </svg>
)

const PowerIcon = () => (
  <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
    <path d="M10 2L6 8H9V16H11V8H14L10 2Z" fill="currentColor"/>
  </svg>
)

function GpuStatus() {
  const { isConnected, lastMessage } = useWebSocket(
    `${WS_URL}/ws/telemetry`,
    {
      reconnect: true,
    }
  )

  const telemetry = lastMessage as GPUTelemetry | null
  const [gpuLoadHistory, setGpuLoadHistory] = useState<number[]>([])
  const [vramHistory, setVramHistory] = useState<number[]>([])

  const memoryUsagePercent = telemetry
    ? (telemetry.memory_used_mb / telemetry.memory_total_mb) * 100
    : 0

  const formatValue = (value: number, decimals: number = 1) => {
    return value.toFixed(decimals)
  }

  // Track GPU load and VRAM history for chart
  useEffect(() => {
    if (telemetry && isConnected) {
      setGpuLoadHistory(prev => {
        const newHistory = [...prev, telemetry.load_pct]
        // Keep last 60 data points for more granular view
        return newHistory.slice(-60)
      })
      setVramHistory(prev => {
        const newHistory = [...prev, memoryUsagePercent]
        // Keep last 60 data points for more granular view
        return newHistory.slice(-60)
      })
    } else if (!isConnected) {
      setGpuLoadHistory([])
      setVramHistory([])
    }
  }, [telemetry, isConnected, memoryUsagePercent])

  const vramDisplay = telemetry && isConnected
    ? `${formatValue(memoryUsagePercent)}%`
    : '--%'

  // Calculate max value for chart scaling
  const maxValue = Math.max(
    gpuLoadHistory.length > 0 ? Math.max(...gpuLoadHistory, 100) : 100,
    vramHistory.length > 0 ? Math.max(...vramHistory, 100) : 100,
    100
  )

  return (
    <div className="gpu-status">
      {/* Header Section */}
      <div className="gpu-header">
        <div className="header-left">
          <div className="gpu-info">
            <span className="gpu-icon">⚡</span>
            <span className="gpu-name-text">{telemetry?.name || 'GPU Monitor'}</span>
          </div>
          <div className="connection-info">
            <span className={`connection-status ${isConnected ? 'connected' : 'disconnected'}`}>
              {isConnected ? 'CONNECTED' : 'DISCONNECTED'}
            </span>
          </div>
        </div>
        <div className="header-right">
          <span className="status-badge">IDLE</span>
        </div>
      </div>

      {/* Metrics Section */}
      <div className="metrics-grid">
        <div className="metric-card">
          <div className="metric-icon">
            <GpuLoadIcon />
          </div>
          <div className="metric-label">GPU Load</div>
          <div className="metric-value">
            {telemetry && isConnected ? `${formatValue(telemetry.load_pct)}%` : '--%'}
          </div>
          <div className="metric-bar">
            <div 
              className="metric-bar-fill gpu-load-fill"
              style={{ width: `${telemetry && isConnected ? telemetry.load_pct : 0}%` }}
            />
          </div>
        </div>

        <div className="metric-card metric-card-vram">
          <div className="metric-icon">
            <VramIcon />
          </div>
          <div className="metric-label">VRAM</div>
          <div className="metric-value">
            {vramDisplay}
          </div>
          <div className="metric-bar">
            <div 
              className="metric-bar-fill vram-fill"
              style={{ width: `${telemetry && isConnected ? memoryUsagePercent : 0}%` }}
            />
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-icon">
            <TempIcon />
          </div>
          <div className="metric-label">Temp</div>
          <div className="metric-value">
            {telemetry && isConnected ? `${formatValue(telemetry.temp_c, 0)}°C` : '--°C'}
          </div>
          <div className="metric-bar">
            <div 
              className="metric-bar-fill temp-fill"
              style={{ width: `${telemetry && isConnected ? Math.min((telemetry.temp_c / 100) * 100, 100) : 0}%` }}
            />
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-icon">
            <PowerIcon />
          </div>
          <div className="metric-label">Power</div>
          <div className="metric-value">
            {telemetry && isConnected ? `${formatValue(telemetry.power_watts, 0)}W` : '--W'}
          </div>
        </div>
      </div>

      {/* Historical Chart */}
      {isConnected && (gpuLoadHistory.length > 0 || vramHistory.length > 0) && (
        <div className="history-chart">
          <div className="chart-container">
            {/* Y-axis labels (percentage) - positioned absolutely to align with grid */}
            <div className="chart-y-labels">
              {[100, 75, 50, 25, 0].map((percent) => {
                // Individual offsets for each label (adjust these values to align with grid lines)
                const offsets: Record<number, number> = {
                  100: -15, // Adjust offset for 100% label
                  75: -8,  // Adjust offset for 75% label
                  50: 0,  // Adjust offset for 50% label
                  25: 7,  // Adjust offset for 25% label
                  0: 15,   // Adjust offset for 0% label
                };
                const offsetPx = offsets[percent] || 0;
                const bottomPercent = percent;
                const bottomPosition = `calc(${bottomPercent}% + ${offsetPx}px)`;
                return (
                  <span 
                    key={`y-label-${percent}`} 
                    className="chart-y-label"
                    style={{ bottom: bottomPosition }}
                  >
                    {percent}%
                  </span>
                );
              })}
            </div>
            
            <svg className="chart-line" viewBox="0 0 100 100" preserveAspectRatio="none">
              {/* Grid lines - Horizontal (percentage) */}
              {[0, 25, 50, 75, 100].map((percent) => {
                // Grid lines represent percentage values, so they should align with the data scale
                // In SVG, y=0 is top, y=100 is bottom
                // Scale the percentage to match maxValue: percent maps to (percent / 100) * maxValue
                // Then convert to SVG coordinates: y = 100 - (percent / 100) * 100
                // But since grid lines are at fixed percentages (0%, 25%, 50%, 75%, 100%),
                // they represent the percentage of maxValue, not absolute percentages
                const y = 100 - percent;
                return (
                  <line
                    key={`h-grid-${percent}`}
                    className="chart-grid-line chart-grid-horizontal"
                    x1="0"
                    y1={y}
                    x2="100"
                    y2={y}
                  />
                );
              })}
              
              {/* Grid lines - Vertical (time) */}
              {[0, 25, 50, 75, 100].map((percent) => (
                <line
                  key={`v-grid-${percent}`}
                  className="chart-grid-line chart-grid-vertical"
                  x1={percent}
                  y1="0"
                  x2={percent}
                  y2="100"
                />
              ))}
              
              {/* GPU Load line */}
              {gpuLoadHistory.length > 1 && (
                <polyline
                  className="chart-line-path chart-line-gpu"
                  points={gpuLoadHistory.map((value, index) => 
                    `${(index / Math.max(gpuLoadHistory.length - 1, 1)) * 100},${100 - (value / maxValue) * 100}`
                  ).join(' ')}
                  fill="none"
                />
              )}
              {/* VRAM line */}
              {vramHistory.length > 1 && (
                <polyline
                  className="chart-line-path chart-line-vram"
                  points={vramHistory.map((value, index) => 
                    `${(index / Math.max(vramHistory.length - 1, 1)) * 100},${100 - (value / maxValue) * 100}`
                  ).join(' ')}
                  fill="none"
                />
              )}
            </svg>
          </div>
          
          <div className="chart-legend">
            <div className="legend-item">
              <span className="legend-color legend-gpu"></span>
              <span className="legend-label">GPU Load</span>
            </div>
            <div className="legend-item">
              <span className="legend-color legend-vram"></span>
              <span className="legend-label">VRAM</span>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default GpuStatus
