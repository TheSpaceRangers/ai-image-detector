import { useCallback, useState } from 'react'
import './App.css'

type Result = {
  label: 'REAL' | 'FAKE'
  confidence: number
  raw_score: number
}

type Status = 'idle' | 'loading' | 'done' | 'error'

export default function App() {
  const [preview, setPreview] = useState<string | null>(null)
  const [result, setResult] = useState<Result | null>(null)
  const [status, setStatus] = useState<Status>('idle')
  const [errorMsg, setErrorMsg] = useState('')
  const [dragging, setDragging] = useState(false)

  const handleFile = useCallback(async (file: File) => {
    if (!file.type.startsWith('image/')) {
      setErrorMsg('Fichier non supporté — choisissez une image.')
      setStatus('error')
      return
    }

    setPreview(URL.createObjectURL(file))
    setResult(null)
    setStatus('loading')
    setErrorMsg('')

    const form = new FormData()
    form.append('file', file)

    try {
      const res = await fetch('/predict', { method: 'POST', body: form })
      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail ?? 'Erreur serveur')
      }
      const data: Result = await res.json()
      setResult(data)
      setStatus('done')
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Erreur inconnue')
      setStatus('error')
    }
  }, [])

  const onInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) handleFile(file)
    e.target.value = ''
  }

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) handleFile(file)
  }

  const reset = () => {
    setPreview(null)
    setResult(null)
    setStatus('idle')
    setErrorMsg('')
  }

  return (
    <div className="app">
      <header>
        <h1>AI Image Detector</h1>
        <p>Dépose une image pour savoir si elle est réelle ou générée par IA</p>
      </header>

      <main>
        {!preview ? (
          <label
            className={`dropzone${dragging ? ' dragging' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
          >
            <input type="file" accept="image/*" onChange={onInputChange} hidden />
            <span className="drop-icon">🖼</span>
            <span className="drop-text">Glisse une image ici</span>
            <span className="drop-sub">ou clique pour parcourir</span>
          </label>
        ) : (
          <div className="result-area">
            <div className="image-preview">
              <img src={preview} alt="Uploaded" />
              <button className="reset-btn" onClick={reset} aria-label="Supprimer">×</button>
            </div>

            {status === 'loading' && (
              <div className="status-box loading">
                <div className="spinner" />
                <span>Analyse en cours…</span>
              </div>
            )}

            {status === 'done' && result && (
              <div className={`status-box result ${result.label.toLowerCase()}`}>
                <div className="label-badge">{result.label}</div>
                <div className="confidence-label">
                  Confiance : {(result.confidence * 100).toFixed(1)}%
                </div>
                <div className="confidence-bar">
                  <div
                    className="confidence-fill"
                    style={{ width: `${result.confidence * 100}%` }}
                  />
                </div>
              </div>
            )}

            {status === 'error' && (
              <div className="status-box error-box">
                <span>⚠ {errorMsg}</span>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  )
}
