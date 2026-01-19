import { useState } from 'react'
import GpuStatus from './components/GpuStatus'
import DocumentUpload from './components/DocumentUpload'
import BatchUpload from './components/BatchUpload'
import TrainingControl from './components/TrainingControl'
import './App.css'

function App() {
  return (
    <div className="app-container">
      <div className="App">
        <header className="app-header">
          <h1>P&ID Vision Trainer</h1>
        </header>
        <main className="main-content">
          <section className="app-section">
            <h2 className="app-section-title">GPU Status</h2>
            <GpuStatus />
          </section>
          <section className="app-section">
            <h2 className="app-section-title">Single Document Upload</h2>
            <DocumentUpload />
          </section>
          <section className="app-section">
            <h2 className="app-section-title">Batch Upload</h2>
            <BatchUpload />
          </section>
          <section className="app-section">
            <h2 className="app-section-title">Training Control</h2>
            <TrainingControl />
          </section>
        </main>
      </div>
    </div>
  )
}

export default App
