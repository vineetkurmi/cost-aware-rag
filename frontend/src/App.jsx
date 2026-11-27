import { useEffect, useRef, useState } from 'react'
import './App.css'

// Backend base URL. Override with VITE_API_URL in frontend/.env.local if needed.
const API_URL = (
  import.meta.env.VITE_API_URL || 'http://localhost:8000'
).replace(/\/$/, '')

// Generous: a cache miss can involve retrieval, a Gemini call and a quality fallback.
const REQUEST_TIMEOUT_MS = 90_000

const EXAMPLE_QUESTIONS = [
  'What is machine learning?',
  'What are the advantages of machine learning?',
  'What benefits does machine learning have?',
  'What is supervised learning?',
]

/** Turn any non-2xx response into a readable message. */
function describeHttpError(status, data, rawText) {
  const detail = data && data.detail

  if (typeof detail === 'string' && detail) return detail

  // FastAPI validation errors (422) return `detail` as a list of objects.
  if (Array.isArray(detail) && detail.length > 0) {
    return detail.map((item) => item.msg || JSON.stringify(item)).join('; ')
  }

  // Non-JSON body, e.g. the plain-text "Internal Server Error" from an unhandled exception.
  if (rawText && !data) {
    return `Server returned ${status}: ${rawText.slice(0, 160)}`
  }

  return `Server returned ${status}.`
}

const formatReason = (reason) =>
  reason ? reason.replace(/_/g, ' ') : 'n/a'

const formatUsd = (value) => `$${Number(value ?? 0).toFixed(8)}`

function App() {
  const [query, setQuery] = useState('')
  const [result, setResult] = useState(null)
  const [latencyMs, setLatencyMs] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [apiStatus, setApiStatus] = useState('checking') // checking | online | offline

  const inputRef = useRef(null)
  const activeRequest = useRef(null)

  // Real health check instead of a hard-coded "API Ready" badge.
  useEffect(() => {
    const controller = new AbortController()

    fetch(`${API_URL}/`, { signal: controller.signal })
      .then((response) => setApiStatus(response.ok ? 'online' : 'offline'))
      .catch((err) => {
        if (err.name !== 'AbortError') setApiStatus('offline')
      })

    return () => controller.abort()
  }, [])

  // Cancel any in-flight request if the component unmounts.
  useEffect(() => () => activeRequest.current?.abort(), [])

  const askQuestion = async () => {
    const trimmed = query.trim()
    if (!trimmed || loading) return

    const controller = new AbortController()
    activeRequest.current = controller

    let timedOut = false
    const timeoutId = setTimeout(() => {
      timedOut = true
      controller.abort()
    }, REQUEST_TIMEOUT_MS)

    const startedAt = performance.now()

    setLoading(true)
    setError(null)
    setResult(null)
    setLatencyMs(null)

    try {
      const response = await fetch(`${API_URL}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: trimmed }),
        signal: controller.signal,
      })

      // Read as text first so a non-JSON error body cannot crash response.json().
      const rawText = await response.text()

      let data = null
      try {
        data = rawText ? JSON.parse(rawText) : null
      } catch {
        data = null
      }

      if (!response.ok) {
        setApiStatus('online') // the server answered, it just reported an error
        setError({
          title: `Request failed (HTTP ${response.status})`,
          message: describeHttpError(response.status, data, rawText),
        })
        return
      }

      if (!data || typeof data !== 'object') {
        setError({
          title: 'Unexpected response',
          message: 'The API returned a response that is not valid JSON.',
        })
        return
      }

      setApiStatus('online')
      setLatencyMs(Math.round(performance.now() - startedAt))
      setResult(data)
    } catch (err) {
      if (err.name === 'AbortError') {
        if (timedOut) {
          setError({
            title: 'Request timed out',
            message: `No response from the API after ${
              REQUEST_TIMEOUT_MS / 1000
            }s. Check the backend terminal for errors.`,
          })
        }
        return
      }

      // fetch() only rejects with a TypeError when the browser never received a usable
      // response: server down, wrong URL, CORS rejection, or a server crash (500 with no
      // CORS headers). The browser deliberately hides which one it was.
      setApiStatus('offline')
      setError({
        title: 'Cannot reach the API',
        message:
          `The browser could not complete a request from ${window.location.origin} ` +
          `to ${API_URL}/query. Make sure the backend is running, that this page is ` +
          `opened at exactly http://localhost:5173 (the origin the backend's CORS ` +
          `allow-list permits), and check the backend terminal for a traceback — ` +
          `an unhandled server error also surfaces in the browser as a CORS failure.`,
      })
    } finally {
      clearTimeout(timeoutId)
      if (activeRequest.current === controller) activeRequest.current = null
      setLoading(false)
    }
  }

  const handleSubmit = (event) => {
    event.preventDefault()
    askQuestion()
  }

  const fillExample = (question) => {
    setQuery(question)
    inputRef.current?.focus()
  }

  const isCacheHit = result?.status === 'cache_hit'
  const diagnostic = result?.cache_diagnostic
  const hasDiagnostic = diagnostic && diagnostic.reason !== undefined

  // A miss with no model means retrieval found nothing relevant, so no LLM was called.
  const statusText = isCacheHit
    ? 'Cached'
    : result && !result.model
      ? 'No relevant context'
      : 'Generated'

  const fallbackLabel = result?.availability_fallback
    ? 'Availability'
    : result?.quality_fallback
      ? 'Quality'
      : 'None'

  const statusLabel = {
    checking: 'Checking API…',
    online: 'API online',
    offline: 'API offline',
  }[apiStatus]

  return (
    <div className="app">
      <header className="navbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">C</div>

          <div>
            <h1>Cost-Aware RAG</h1>
            <p>Intelligent retrieval • caching • routing</p>
          </div>
        </div>

        <div className={`status ${apiStatus}`} title={API_URL} role="status">
          <span className="status-dot" aria-hidden="true"></span>
          {statusLabel}
        </div>
      </header>

      <main className="main">
        <section className="hero">
          <span className="eyebrow">AI INFERENCE OPTIMIZATION</span>

          <h2>
            Ask questions.
            <br />
            <span>Spend less on every answer.</span>
          </h2>

          <p className="hero-text">
            A cost-aware RAG system combining semantic caching,
            retrieval, adaptive routing, and quality control.
          </p>
        </section>

        <section className="query-card">
          <form onSubmit={handleSubmit}>
            <label htmlFor="query">Your question</label>

            <div className="input-row">
              <input
                id="query"
                ref={inputRef}
                type="text"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="e.g. What is machine learning?"
                readOnly={loading}
                autoComplete="off"
                autoFocus
              />

              <button type="submit" disabled={loading || !query.trim()}>
                {loading ? (
                  <>
                    <span className="spinner" aria-hidden="true"></span>
                    Thinking
                  </>
                ) : (
                  'Ask'
                )}
              </button>
            </div>
          </form>

          <div className="examples">
            <span>Try</span>
            {EXAMPLE_QUESTIONS.map((question) => (
              <button
                type="button"
                key={question}
                className="chip"
                onClick={() => fillExample(question)}
                disabled={loading}
              >
                {question}
              </button>
            ))}
          </div>

          {error && (
            <div className="error-message" role="alert">
              <strong>{error.title}</strong>
              <p>{error.message}</p>
            </div>
          )}
        </section>

        {result && (
          <section className="result-card" aria-live="polite">
            <div className="result-top">
              <span className="section-label">RESPONSE</span>

              <div className="result-flags">
                {latencyMs !== null && (
                  <span className="latency">{latencyMs} ms</span>
                )}

                <span className={`cache-badge ${isCacheHit ? 'hit' : 'miss'}`}>
                  {isCacheHit ? '● CACHE HIT' : '● CACHE MISS'}
                </span>
              </div>
            </div>

            <div className="asked">
              <span>Question</span>
              <p>{result.query}</p>
            </div>

            <h3>Answer</h3>

            <p className="answer">{result.answer}</p>

            <div className="result-metrics">
              <div>
                <span>Status</span>
                <strong>{statusText}</strong>
              </div>

              <div>
                <span>Similarity</span>
                <strong>
                  {typeof result.similarity === 'number'
                    ? result.similarity.toFixed(4)
                    : '—'}
                </strong>
              </div>

              <div>
                <span>Model</span>
                <strong>
                  {result.model || (isCacheHit ? 'No LLM call' : '—')}
                </strong>
              </div>

              <div>
                <span>{isCacheHit ? 'Cost saved' : 'Cost'}</span>
                <strong>
                  {formatUsd(
                    isCacheHit
                      ? result.estimated_saved_cost_usd
                      : result.estimated_cost_usd,
                  )}
                </strong>
              </div>
            </div>

            {!isCacheHit && (
              <div className="result-details">
                <div>
                  <span>Model tier</span>
                  <strong>{result.model_type || '—'}</strong>
                </div>

                <div>
                  <span>Complexity</span>
                  <strong>{result.complexity_score ?? '—'}</strong>
                </div>

                <div>
                  <span>Tokens (in / out / total)</span>
                  <strong>
                    {result.input_tokens ?? '—'} /{' '}
                    {result.output_tokens ?? '—'} /{' '}
                    {result.total_tokens ?? '—'}
                  </strong>
                </div>

                <div>
                  <span>Fallback</span>
                  <strong>{fallbackLabel}</strong>
                </div>
              </div>
            )}

            {hasDiagnostic && (
              <div className="cache-check">
                <span>Cache check</span>
                <p>
                  <strong>{formatReason(diagnostic.reason)}</strong>
                  {typeof diagnostic.best_similarity === 'number' &&
                    typeof diagnostic.threshold === 'number' && (
                      <>
                        {' '}
                        · best similarity{' '}
                        {diagnostic.best_similarity.toFixed(4)} vs threshold{' '}
                        {diagnostic.threshold.toFixed(2)}
                      </>
                    )}
                </p>
              </div>
            )}

            {isCacheHit && result.matched_query && (
              <div className="matched-query">
                <span>Matched cached query</span>
                <p>{result.matched_query}</p>
              </div>
            )}

            {Array.isArray(result.sources) && result.sources.length > 0 && (
              <div className="sources">
                <span className="section-label">RETRIEVAL</span>

                <h3>Sources</h3>

                {result.sources.map((source, index) => (
                  <div className="source" key={index}>
                    <span>
                      Source {index + 1}
                      {source.metadata?.source && ` · ${source.metadata.source}`}
                      {typeof source.similarity === 'number' &&
                        ` · similarity ${source.similarity.toFixed(3)}`}
                    </span>
                    <p>{source.content}</p>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        <section className="architecture">
          <span className="section-label">SYSTEM FLOW</span>

          <div className="flow">
            <div>Query</div>
            <span aria-hidden="true">→</span>
            <div>Semantic Cache</div>
            <span aria-hidden="true">→</span>
            <div>RAG Retrieval</div>
            <span aria-hidden="true">→</span>
            <div>Adaptive Routing</div>
            <span aria-hidden="true">→</span>
            <div>Answer</div>
          </div>
        </section>
      </main>

      <footer>
        <span>Cost-Aware RAG</span>
        <span>Semantic caching • RAG • Adaptive routing</span>
      </footer>
    </div>
  )
}

export default App
