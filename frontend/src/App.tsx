import { useEffect, useMemo, useState } from 'react'
import type { ChangeEvent, DragEvent } from 'react'
import './App.css'

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '')
const MAX_FILE_SIZE = 25 * 1024 * 1024

type DemoSample = {
  title: string
  category: string
  caption: string
  filename: string
  audio_url: string
  image_url: string | null
}

type FoldResult = {
  fold: number
  accuracy: number
  f1_macro: number
}

type Metrics = {
  mean_accuracy: number
  mean_f1_macro: number
  unique_test_samples: number
  test_samples_appear_once: boolean
  evaluation_protocol: string
  fold_results: FoldResult[]
}

type Prediction = {
  label: string
  confidence: number
  processed_seconds: number
  image_url: string | null
  top_predictions: { label: string; probability: number }[]
}

type Health = {
  status: string
  model: string
  model_bundle_available: boolean
}

type HistoryItem = {
  id: number
  filename: string
  label: string
  confidence: number
}

function apiUrl(path: string) {
  return `${API_BASE}${path}`
}

function prettyLabel(label: string) {
  return label.replaceAll('_', ' ')
}

function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [demos, setDemos] = useState<DemoSample[]>([])
  const [mode, setMode] = useState<'upload' | 'demo'>('upload')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [selectedDemo, setSelectedDemo] = useState<DemoSample | null>(null)
  const [fileUrl, setFileUrl] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [serviceError, setServiceError] = useState('')

  useEffect(() => {
    let cancelled = false

    async function loadDashboard() {
      try {
        const [healthResponse, metricsResponse, demosResponse] =
          await Promise.all([
            fetch(apiUrl('/api/health')),
            fetch(apiUrl('/api/metrics')),
            fetch(apiUrl('/api/demos')),
          ])

        if (!healthResponse.ok || !metricsResponse.ok || !demosResponse.ok) {
          throw new Error('The audio service returned an error.')
        }

        const [healthData, metricsData, demoData] = await Promise.all([
          healthResponse.json() as Promise<Health>,
          metricsResponse.json() as Promise<Metrics>,
          demosResponse.json() as Promise<DemoSample[]>,
        ])

        if (!cancelled) {
          setHealth(healthData)
          setMetrics(metricsData)
          setDemos(demoData)
          setServiceError('')
        }
      } catch {
        if (!cancelled) {
          setServiceError(
            'The API is not reachable. Start the FastAPI backend and refresh this page.',
          )
        }
      }
    }

    void loadDashboard()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!fileUrl) return
    return () => {
      URL.revokeObjectURL(fileUrl)
    }
  }, [fileUrl])

  const audioUrl = useMemo(() => {
    if (selectedFile) return fileUrl
    if (selectedDemo) return apiUrl(selectedDemo.audio_url)
    return null
  }, [fileUrl, selectedDemo, selectedFile])

  const modelReady = Boolean(health?.status === 'online' && health.model_bundle_available)

  function resetResult() {
    setPrediction(null)
    setError('')
  }

  function chooseFile(file: File | undefined) {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.wav')) {
      setError('Please choose a WAV audio file.')
      return
    }
    if (file.size > MAX_FILE_SIZE) {
      setError('The file is larger than 25 MB. Choose a smaller WAV file.')
      return
    }

    setError('')
    setSelectedDemo(null)
    setSelectedFile(file)
    setFileUrl(URL.createObjectURL(file))
    resetResult()
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    chooseFile(event.currentTarget.files?.[0])
    event.currentTarget.value = ''
  }

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault()
    setDragging(false)
    chooseFile(event.dataTransfer.files[0])
  }

  function chooseDemo(sample: DemoSample) {
    setMode('demo')
    setSelectedFile(null)
    setFileUrl(null)
    setSelectedDemo(sample)
    resetResult()
  }

  async function analyzeAudio() {
    if (!modelReady || (!selectedFile && !selectedDemo)) return

    setLoading(true)
    setError('')

    try {
      let file = selectedFile
      if (!file && selectedDemo) {
        const sampleResponse = await fetch(apiUrl(selectedDemo.audio_url))
        if (!sampleResponse.ok) {
          throw new Error('Could not load the selected demo audio.')
        }
        const sampleBlob = await sampleResponse.blob()
        file = new File([sampleBlob], selectedDemo.filename, {
          type: 'audio/wav',
        })
      }
      if (!file) return

      const formData = new FormData()
      formData.append('file', file)
      const response = await fetch(apiUrl('/api/predict'), {
        method: 'POST',
        body: formData,
      })
      const result = (await response.json()) as Prediction & { detail?: string }
      if (!response.ok) {
        throw new Error(result.detail ?? 'Could not analyze this audio.')
      }

      setPrediction(result)
      setHistory((previous) =>
        [
          {
            id: Date.now(),
            filename: file.name,
            label: result.label,
            confidence: result.confidence,
          },
          ...previous,
        ].slice(0, 4),
      )
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : 'Something went wrong while analyzing the audio.',
      )
    } finally {
      setLoading(false)
    }
  }

  const activeName = selectedFile?.name ?? selectedDemo?.title ?? ''

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="AcoustiSense home">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 36 36">
              <path d="M5 19h4l3-9 5 17 4-13 3 8h7" />
            </svg>
          </span>
          <span className="brand-copy">
            <strong>Acousti<span>Sense</span></strong>
            <small>ENVIRONMENTAL AUDIO INTELLIGENCE</small>
          </span>
        </a>

        <nav className="topnav" aria-label="Main navigation">
          <a href="#analyze">Analyze audio</a>
          <a href="#performance">Model performance</a>
        </nav>

        <div
          className={`service-status ${modelReady ? 'is-online' : 'is-offline'}`}
          role="status"
        >
          <span className="status-dot" />
          {modelReady ? 'PANNs service online' : 'Connecting to model'}
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow">
              <span className="eyebrow-line" />
              SOUND AWARENESS, REIMAGINED
            </div>
            <h1>
              Hear the world
              <br />
              <em>more clearly.</em>
            </h1>
            <p>
              Explore environmental sounds with an AudioSet-pretrained PANNs
              model and an interactive, five-model classifier.
            </p>
            <a className="text-link" href="#analyze">
              Start analyzing <span aria-hidden="true">↓</span>
            </a>
          </div>
          <div className="hero-visual" aria-hidden="true">
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <div className="sound-core">
              <span />
              <span />
              <span />
              <span />
              <span />
            </div>
            <div className="visual-caption">
              <span>LIVE SOUND</span>
              <strong>50 environmental classes</strong>
            </div>
          </div>
        </section>

        <section className="metrics-strip" id="performance">
          <div className="metric-card primary-metric">
            <span className="metric-label">5-FOLD CV ACCURACY</span>
            <strong>{metrics ? `${metrics.mean_accuracy.toFixed(2)}%` : '—'}</strong>
            <span className="metric-footnote">Official ESC-50 evaluation</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">MEAN MACRO F1</span>
            <strong>{metrics ? `${metrics.mean_f1_macro.toFixed(2)}%` : '—'}</strong>
            <span className="metric-footnote">Balanced across 50 classes</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">TEST CLIPS</span>
            <strong>{metrics?.unique_test_samples.toLocaleString() ?? '—'}</strong>
            <span className="metric-footnote">
              Each clip tested once
            </span>
          </div>
          <div className="metric-note">
            <span className="note-icon" aria-hidden="true">i</span>
            <p>
              These are mean scores from five held-out folds. The live
              probability-averaged ensemble has not been evaluated separately.
            </p>
          </div>
        </section>

        {serviceError && (
          <div className="service-error" role="alert">
            <strong>Audio service unavailable</strong>
            <span>{serviceError}</span>
          </div>
        )}

        {health && !health.model_bundle_available && (
          <div className="service-error" role="alert">
            <strong>PANNs model bundle not found</strong>
            <span>Check that the backend can access the models folder.</span>
          </div>
        )}

        <section className="workspace-grid" id="analyze">
          <div className="panel analyzer-panel">
            <div className="panel-heading">
              <div>
                <span className="section-index">01 / AUDIO INPUT</span>
                <h2>Give the model a sound</h2>
                <p>Upload a WAV clip or start with one of the prepared samples.</p>
              </div>
              <span className="duration-chip">5 SEC ANALYSIS WINDOW</span>
            </div>

            <div className="mode-tabs" role="tablist" aria-label="Audio source">
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'upload'}
                className={mode === 'upload' ? 'active' : ''}
                onClick={() => {
                  setMode('upload')
                  setSelectedDemo(null)
                  setFileUrl(null)
                  resetResult()
                }}
              >
                Upload a clip
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'demo'}
                className={mode === 'demo' ? 'active' : ''}
                onClick={() => {
                  setMode('demo')
                  setSelectedFile(null)
                  setFileUrl(null)
                  resetResult()
                }}
              >
                Try a demo
              </button>
            </div>

            {mode === 'upload' ? (
              <label
                className={`drop-zone ${dragging ? 'is-dragging' : ''}`}
                onDragOver={(event) => {
                  event.preventDefault()
                  setDragging(true)
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
              >
                <input
                  type="file"
                  accept=".wav,audio/wav"
                  onChange={handleFileChange}
                />
                <span className="upload-glyph" aria-hidden="true">
                  <svg viewBox="0 0 24 24">
                    <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v4h16v-4" />
                  </svg>
                </span>
                <strong>
                  {selectedFile ? selectedFile.name : 'Drop your WAV file here'}
                </strong>
                <span>
                  {selectedFile
                    ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · Ready to analyze`
                    : 'or click to browse · WAV only · up to 25 MB'}
                </span>
                <span className="browse-button">
                  {selectedFile ? 'Choose another file' : 'Browse files'}
                </span>
              </label>
            ) : (
              <div className="demo-area">
                <div className="demo-toolbar">
                  <span>CHOOSE A PREPARED ESC-50 CLIP</span>
                  <span>{demos.length} samples</span>
                </div>
                <div className="demo-grid">
                  {demos.map((sample) => (
                    <button
                      type="button"
                      className={`demo-card ${selectedDemo?.filename === sample.filename ? 'selected' : ''}`}
                      key={sample.filename}
                      onClick={() => chooseDemo(sample)}
                    >
                      {sample.image_url ? (
                        <img
                          src={apiUrl(sample.image_url)}
                          alt={`${prettyLabel(sample.category)} example`}
                        />
                      ) : (
                        <span className="demo-image-placeholder" aria-hidden="true">♪</span>
                      )}
                      <span className="demo-card-copy">
                        <strong>{prettyLabel(sample.category)}</strong>
                        <small>{sample.title}</small>
                      </span>
                      <span className="demo-play" aria-hidden="true">▶</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {audioUrl && (
              <div className="audio-preview">
                <div className="preview-label">
                  <span className="playing-bars" aria-hidden="true"><i /><i /><i /></span>
                  <span>PREVIEWING <strong>{activeName}</strong></span>
                </div>
                <audio controls src={audioUrl} aria-label="Selected audio preview" />
              </div>
            )}

            {error && <div className="error-message" role="alert">{error}</div>}

            <div className="analyze-row">
              <span className="privacy-note">
                Audio is analyzed by the project API; only the first 5 seconds are used.
              </span>
              <button
                type="button"
                className="analyze-button"
                onClick={() => void analyzeAudio()}
                disabled={!modelReady || (!selectedFile && !selectedDemo) || loading}
              >
                {loading ? (
                  <>
                    <span className="spinner" />
                    Analyzing…
                  </>
                ) : (
                  <>
                    Analyze sound <span aria-hidden="true">↗</span>
                  </>
                )}
              </button>
            </div>
          </div>

          <aside className="panel result-panel" aria-live="polite">
            <div className="panel-heading result-heading">
              <div>
                <span className="section-index">02 / MODEL OUTPUT</span>
                <h2>Sound intelligence</h2>
                <p>Your prediction and the closest alternatives.</p>
              </div>
              <span className="result-symbol" aria-hidden="true">⌁</span>
            </div>

            {prediction ? (
              <div className="prediction-result">
                {prediction.image_url && (
                  <img
                    className="result-image"
                    src={apiUrl(prediction.image_url)}
                    alt={`${prettyLabel(prediction.label)} sound category`}
                  />
                )}
                <span className="result-kicker">DETECTED SOUND</span>
                <h3>{prettyLabel(prediction.label)}</h3>
                <div className="confidence-line">
                  <span>Top model score</span>
                  <strong>{prediction.confidence.toFixed(1)}%</strong>
                </div>
                <div className="probability-list">
                  {prediction.top_predictions.map((item, index) => (
                    <div className="probability-item" key={item.label}>
                      <div className="probability-copy">
                        <span><b>{String(index + 1).padStart(2, '0')}</b> {prettyLabel(item.label)}</span>
                        <strong>{item.probability.toFixed(1)}%</strong>
                      </div>
                      <div className="probability-track">
                        <span style={{ width: `${Math.min(item.probability, 100)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
                <p className="result-disclaimer">
                  Scores are model probabilities, not calibrated safety alerts.
                </p>
              </div>
            ) : (
              <div className="empty-result">
                <div className="empty-wave" aria-hidden="true">
                  <span /><span /><span /><span /><span /><span /><span />
                </div>
                <strong>Waiting for a sound</strong>
                <p>Choose an audio clip, then run the analysis to see the model output here.</p>
              </div>
            )}
          </aside>
        </section>

        <section className="lower-grid">
          <div className="panel folds-panel">
            <div className="panel-heading compact-heading">
              <div>
                <span className="section-index">03 / EVALUATION</span>
                <h2>Across five test folds</h2>
              </div>
              <span className="fold-protocol">ESC-50 OFFICIAL SPLIT</span>
            </div>
            <div className="fold-list">
              {metrics?.fold_results.map((fold) => (
                <div className="fold-row" key={fold.fold}>
                  <span>Fold {fold.fold}</span>
                  <div className="fold-track">
                    <span style={{ width: `${fold.accuracy}%` }} />
                  </div>
                  <strong>{fold.accuracy.toFixed(1)}%</strong>
                </div>
              ))}
            </div>
            <p className="fold-caption">
              Each of the 2,000 ESC-50 clips appears in exactly one held-out test fold.
            </p>
          </div>

          <div className="panel history-panel">
            <div className="panel-heading compact-heading">
              <div>
                <span className="section-index">04 / THIS SESSION</span>
                <h2>Recent analyses</h2>
              </div>
              <span className="history-count">{history.length} / 4</span>
            </div>
            {history.length ? (
              <ul className="history-list">
                {history.map((item) => (
                  <li key={item.id}>
                    <span className="history-wave" aria-hidden="true">〰</span>
                    <span className="history-copy">
                      <strong>{prettyLabel(item.label)}</strong>
                      <small>{item.filename}</small>
                    </span>
                    <b>{item.confidence.toFixed(1)}%</b>
                  </li>
                ))}
              </ul>
            ) : (
              <div className="history-empty">
                Your latest predictions will appear here during this session.
              </div>
            )}
          </div>
        </section>
      </main>

      <footer className="footer">
        <a className="footer-brand" href="https://github.com/nidhikumari244/environmental-audio-recognition" target="_blank" rel="noreferrer">
          AcoustiSense <span>↗</span>
        </a>
        <span>Research prototype · ESC-50 · PANNs CNN14 + SVM</span>
        <a href="https://github.com/nidhikumari244/environmental-audio-recognition" target="_blank" rel="noreferrer">
          View source code
        </a>
      </footer>
    </div>
  )
}

export default App
