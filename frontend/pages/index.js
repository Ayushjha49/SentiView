/* ═══════════════════════════════════════════════════
   pages/index.js — SentiView · YouTube Sentiment AI
   Warm cream editorial theme. Stage 7a: plain-language landing,
   example videos, top/latest sample choice, URL check as you type,
   accessibility and 360 px layout.
   ═══════════════════════════════════════════════════ */

import { useState, useEffect, useRef } from 'react'
import Head from 'next/head'
import LoadingAnimation from '../components/LoadingAnimation'
import ResultsDashboard from '../components/ResultsDashboard'
import EXAMPLES from '../lib/examples'
import { checkUrl } from '../lib/youtube.mjs'
import { followJob, initialProgress, reduceProgress } from '../lib/jobs.mjs'
import { DEFAULT_MODEL, modelOptions, validModel } from '../lib/models.mjs'
import { DEFAULT_COUNT, SAMPLE_LIMITS, STEP, clampCount, countForType, estimateText } from '../lib/sample.mjs'

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

/* ─── Topbar ─────────────────────────────────────── */
function Logo() {
  return (
    <>
      <span
        aria-hidden="true"
        style={{
          width: 34,
          height: 34,
          borderRadius: 10,
          background: '#0F172A',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          flexShrink: 0,
        }}
      >
        <svg width="15" height="15" viewBox="0 0 24 24" fill="white">
          <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 14.5v-9l6 4.5-6 4.5z" />
        </svg>
      </span>
      <span style={{ display: 'block', textAlign: 'left' }}>
        <span
          style={{
            display: 'block',
            fontSize: 15,
            fontWeight: 800,
            letterSpacing: '-0.028em',
            color: '#0F172A',
            lineHeight: 1.2,
            fontFamily: "'Plus Jakarta Sans', sans-serif",
          }}
        >
          SentiView
        </span>
        <span
          className="font-mono"
          style={{ display: 'block', fontSize: 10, color: 'var(--ink-subtle)', letterSpacing: '0.06em' }}
        >
          YouTube comment mood
        </span>
      </span>
    </>
  )
}

function Topbar({ onReset, inResults }) {
  const logoStyle = { display: 'flex', alignItems: 'center', gap: 10, userSelect: 'none' }
  return (
    <header className="topbar">
      <div className="topbar-inner">
        {inResults ? (
          <button
            className="btn-ghost"
            onClick={onReset}
            style={logoStyle}
            aria-label="SentiView — back to search"
          >
            <Logo />
          </button>
        ) : (
          <div style={logoStyle}>
            <Logo />
          </div>
        )}

        {inResults && (
          <button
            className="btn-ghost"
            onClick={onReset}
            style={{ fontSize: 13, color: 'var(--ink-subtle)', fontWeight: 600, padding: '8px 4px' }}
          >
            <span aria-hidden="true">←</span> New search
          </button>
        )}
      </div>
    </header>
  )
}

/* ─── Error banner ───────────────────────────────── */
function ErrorBanner({ message, onDismiss }) {
  return (
    <div
      role="alert"
      style={{
        width: '100%',
        maxWidth: 630,
        marginBottom: 16,
        background: '#FEF2F2',
        border: '1px solid #FECACA',
        borderRadius: 14,
        padding: '14px 18px',
        display: 'flex',
        alignItems: 'flex-start',
        gap: 12,
      }}
    >
      <svg
        width="16"
        height="16"
        viewBox="0 0 16 16"
        fill="none"
        aria-hidden="true"
        style={{ flexShrink: 0, marginTop: 1 }}
      >
        <circle cx="8" cy="8" r="8" fill="#DC2626" />
        <path d="M8 4.5v4M8 11v.5" stroke="white" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
      <div style={{ flex: 1, fontSize: 13, color: '#991B1B', lineHeight: 1.5 }}>
        <strong>Analysis failed — </strong>
        {message}
      </div>
      <button
        className="btn-ghost"
        onClick={onDismiss}
        aria-label="Dismiss error"
        style={{ color: '#991B1B', fontSize: 18, lineHeight: 1, marginTop: -4, padding: '2px 6px' }}
      >
        <span aria-hidden="true">×</span>
      </button>
    </div>
  )
}

/* ─── Sample options ─────────────────────────────── */
// Two sample types (PLAN decision BE-15, option B). YouTube only returns about
// 1,200 "most relevant" comments; Latest goes up to 20,000. Limits, quick picks
// and the time estimate live in lib/sample.mjs. Default 1,000 comments.
const SAMPLE_TYPES = [
  { id: 'relevance', title: 'Top comments', sub: 'The ones YouTube shows first. Up to ~1,200.' },
  { id: 'time', title: 'Latest comments', sub: 'Newest first. Up to 20,000.' },
]

const fmt = (n) => n.toLocaleString('en-US')

const PLAIN_TAGS = ['Free, no sign-up'] // other facts are in the subtitle

/* ─── Search form card ───────────────────────────── */
function SearchForm({ onSubmit, loading, model, setModel, models, order, setOrder, maxN, setMaxN }) {
  const [url, setUrl] = useState('')
  const [touched, setTouched] = useState(false) // show "invalid" only after a pause or blur
  const [typed, setTyped] = useState(String(maxN)) // number box text; corrected on blur
  const inputRef = useRef(null)

  useEffect(() => {
    const t = setTimeout(() => inputRef.current?.focus(), 300)
    return () => clearTimeout(t)
  }, [])

  // Don't flag a link as wrong while it is still being typed.
  useEffect(() => {
    if (!url) {
      setTouched(false)
      return
    }
    const t = setTimeout(() => setTouched(true), 700)
    return () => clearTimeout(t)
  }, [url])

  const check = checkUrl(url)
  const isValid = check.state === 'valid'
  const showMsg = check.state === 'valid' || (check.state === 'invalid' && touched)
  const limits = SAMPLE_LIMITS[order] || SAMPLE_LIMITS.relevance
  const estimate = estimateText(maxN, model)
  const modelName = models.find((m) => m.id === model)?.label || ''

  // Slider, quick picks and type changes update the number box.
  useEffect(() => setTyped(String(maxN)), [maxN])

  // While typing, follow the slider only for numbers that are already valid;
  // anything else is corrected on blur (or on submit).
  const onType = (text) => {
    setTyped(text)
    const n = Number(text)
    if (text.trim() !== '' && clampCount(n, order) === n) setMaxN(n)
  }
  const commitTyped = () => {
    const n = clampCount(typed, order)
    setMaxN(n)
    setTyped(String(n))
    return n
  }

  const submit = (e) => {
    e?.preventDefault()
    if (!isValid) {
      setTouched(true)
      inputRef.current?.focus()
      return
    }
    if (loading) return
    onSubmit({ url: url.trim(), model, max_comments: commitTyped(), order })
  }

  const pickSample = (type) => {
    setOrder(type.id)
    setMaxN(countForType(clampCount(typed, order), type.id))
  }

  const pickExample = (ex) => {
    setUrl(`https://www.youtube.com/watch?v=${ex.id}`)
    setTouched(true)
    inputRef.current?.focus()
  }

  return (
    <form
      className="card anim-u3"
      style={{ width: '100%', maxWidth: 630, overflow: 'hidden' }}
      onSubmit={submit}
      noValidate
      aria-label="Analyze a YouTube video"
    >
      <div className="form-pad">
        <label htmlFor="video-url" className="field-label">
          YouTube video link
        </label>

        {/* Input row */}
        <div className="search-row">
          <div style={{ flex: 1, position: 'relative', minWidth: 0 }}>
            <svg
              width="17"
              height="17"
              viewBox="0 0 24 24"
              aria-hidden="true"
              style={{
                position: 'absolute',
                left: 13,
                top: '50%',
                transform: 'translateY(-50%)',
                pointerEvents: 'none',
              }}
            >
              <rect x="2" y="6" width="20" height="14" rx="3" fill="#FF0000" opacity="0.9" />
              <path d="M10 9.5l5 3-5 3V9.5z" fill="white" />
            </svg>
            <input
              id="video-url"
              ref={inputRef}
              className="sv-input"
              type="url"
              inputMode="url"
              autoComplete="off"
              spellCheck={false}
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              onBlur={() => url && setTouched(true)}
              placeholder="https://youtube.com/watch?v=..."
              aria-invalid={check.state === 'invalid' && touched ? 'true' : 'false'}
              aria-describedby="video-url-msg"
              style={{
                paddingRight: url ? 40 : 14,
                borderColor: check.state === 'invalid' && touched ? 'var(--negative)' : undefined,
              }}
            />
            {url && (
              <button
                type="button"
                className="btn-ghost"
                onClick={() => {
                  setUrl('')
                  inputRef.current?.focus()
                }}
                aria-label="Clear link"
                style={{
                  position: 'absolute',
                  right: 6,
                  top: '50%',
                  transform: 'translateY(-50%)',
                  color: 'var(--ink-subtle)',
                  fontSize: 18,
                  lineHeight: 1,
                  padding: '6px 8px',
                }}
              >
                <span aria-hidden="true">×</span>
              </button>
            )}
          </div>

          <button
            type="submit"
            className="btn-primary analyze-btn"
            disabled={loading || check.state === 'invalid' || !url.trim()}
          >
            {loading ? (
              <>
                <span
                  aria-hidden="true"
                  style={{
                    width: 14,
                    height: 14,
                    border: '2px solid rgba(255,255,255,0.3)',
                    borderTopColor: '#fff',
                    borderRadius: '50%',
                    display: 'inline-block',
                    animation: 'sv-spin 0.7s linear infinite',
                  }}
                />
                Analyzing
              </>
            ) : (
              <>
                Analyze <span aria-hidden="true">→</span>
              </>
            )}
          </button>
        </div>

        {/* As-you-type URL check */}
        <p
          id="video-url-msg"
          className="url-msg"
          aria-live="polite"
          style={{ color: check.state === 'valid' ? 'var(--positive-text)' : 'var(--negative-text)' }}
        >
          {showMsg ? (
            <>
              <span aria-hidden="true">{check.state === 'valid' ? '✓ ' : '! '}</span>
              {check.message}
            </>
          ) : (
            <span style={{ color: 'var(--ink-subtle)' }}>
              Works with youtube.com, youtu.be, Shorts and live links.
            </span>
          )}
        </p>

        {/* Example videos */}
        <div className="examples" role="group" aria-labelledby="examples-label">
          <span id="examples-label" className="examples-label">
            Try an example:
          </span>
          {EXAMPLES.map((ex) => (
            <button
              key={ex.id}
              type="button"
              className="example-btn"
              onClick={() => pickExample(ex)}
              aria-label={`Fill in an example: ${ex.lang} ${ex.label.toLowerCase()}`}
            >
              <strong>{ex.lang}</strong>
              <span>{ex.label}</span>
            </button>
          ))}
        </div>

        {/* Sample type */}
        <fieldset className="opt-group">
          <legend className="label-caps">Which comments?</legend>
          <div className="sample-row">
            {SAMPLE_TYPES.map((type) => (
              <label key={type.id} className={`sample-card${order === type.id ? ' is-on' : ''}`}>
                <input
                  type="radio"
                  name="sample-type"
                  value={type.id}
                  checked={order === type.id}
                  onChange={() => pickSample(type)}
                  className="sr-only"
                />
                <span className="sample-title">{type.title}</span>
                <span className="sample-sub">{type.sub}</span>
              </label>
            ))}
          </div>
        </fieldset>

        {/* Model: always visible */}
        <fieldset className="opt-group">
          <legend className="label-caps">Model</legend>
          <div className="model-row">
            {models.map((opt) => (
              <button
                key={opt.id}
                type="button"
                aria-pressed={model === opt.id}
                className={`model-btn${model === opt.id ? ' is-on' : ''}`}
                disabled={opt.disabled}
                title={opt.note || undefined}
                onClick={() => setModel(opt.id)}
              >
                <span className="model-name">{opt.label}</span>
                <span className="model-sub">{opt.note || opt.sub}</span>
              </button>
            ))}
          </div>
        </fieldset>

        {/* How many: slider and number box stay in sync */}
        <fieldset className="opt-group">
          <legend className="label-caps">How many comments?</legend>
          <div className="count-row">
            <label htmlFor="count-slider" className="sr-only">
              Number of comments to analyze
            </label>
            <input
              id="count-slider"
              type="range"
              min={limits.min}
              max={limits.max}
              step={STEP}
              value={maxN}
              onChange={(e) => setMaxN(Number(e.target.value))}
              aria-valuetext={`${fmt(maxN)} comments`}
              aria-describedby="count-estimate"
            />
            <label className="count-box">
              <span className="sr-only">
                Number of comments, {fmt(limits.min)} to {fmt(limits.max)}
              </span>
              <input
                type="number"
                inputMode="numeric"
                min={limits.min}
                max={limits.max}
                step={STEP}
                value={typed}
                onChange={(e) => onType(e.target.value)}
                onBlur={commitTyped}
                aria-describedby="count-estimate"
              />
            </label>
          </div>
          <div className="chip-row" role="group" aria-label="Quick picks" style={{ marginTop: 10 }}>
            {limits.presets.map((n) => (
              <button
                key={n}
                type="button"
                className={`chip${maxN === n ? ' is-on' : ''}`}
                aria-pressed={maxN === n}
                onClick={() => setMaxN(n)}
              >
                {fmt(n)}
              </button>
            ))}
          </div>
          <p id="count-estimate" className="opt-note count-estimate" aria-live="polite">
            {estimate.time}
            {modelName ? ` with ${modelName}` : ''}.{estimate.hint ? ` ${estimate.hint}` : ''}
          </p>
          {order === 'relevance' && (
            <p className="opt-note">
              YouTube only shares about 1,200 top comments. Choose Latest for up to 20,000.
            </p>
          )}
        </fieldset>
      </div>

      {/* Footer strip */}
      <div className="input-footer" style={{ marginTop: 14 }}>
        <ul className="tag-row">
          {PLAIN_TAGS.map((tag) => (
            <li key={tag} className="tag">
              <span aria-hidden="true" className="tag-dot" />
              {tag}
            </li>
          ))}
        </ul>
      </div>
    </form>
  )
}

/* ─── Idle / hero page ───────────────────────────── */
function HeroPage({ onSubmit, loading, error, onDismissError, ...formProps }) {
  return (
    <main id="main" className="hero">
      <h1
        className="font-serif hero-title anim-u1"
        style={{
          fontSize: 'clamp(28px, 4.2vw, 50px)',
          lineHeight: 1.14,
          color: '#0F172A',
          textAlign: 'center',
          marginBottom: 14,
          fontStyle: 'italic',
          maxWidth: 780,
          letterSpacing: '-0.015em',
          fontWeight: 500,
        }}
      >
        Vibe Check: A Deep Dive into{' '}
        <em style={{ color: 'var(--positive-text)', fontStyle: 'italic' }}>YouTube Audience Sentiment</em>
      </h1>

      <p className="hero-sub anim-u2">
        Paste a YouTube link and see how viewers feel about the video. SentiView reads the comments and sorts
        each one into <strong>positive</strong>, <strong>negative</strong> or <strong>neutral</strong> — in
        English, Nepali, Hindi, and mixed comments like Hinglish or{' '}
        <span style={{ whiteSpace: 'nowrap' }}>Nepali-English</span>.
      </p>

      <ol className="how-it-works anim-u2" aria-label="How it works">
        <li>
          <span aria-hidden="true">1</span> Paste a link
        </li>
        <li>
          <span aria-hidden="true">2</span> We fetch the comments
        </li>
        <li>
          <span aria-hidden="true">3</span> See the mood breakdown
        </li>
      </ol>

      {error && <ErrorBanner message={error} onDismiss={onDismissError} />}

      <SearchForm onSubmit={onSubmit} loading={loading} {...formProps} />
    </main>
  )
}

/* ─── Main page ──────────────────────────────────── */
const errorMessage = (data, status) =>
  typeof data.error === 'string'
    ? data.error
    : typeof data.detail === 'string'
      ? data.detail
      : `Server error (HTTP ${status})`

export default function Home() {
  const [state, setState] = useState('idle') // idle | loading | results
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [model, setModel] = useState(DEFAULT_MODEL) // lifted up — survives error remount
  const [health, setHealth] = useState(null) // GET /api/health: which models the server can run
  const [order, setOrder] = useState('relevance') // 'relevance' = top, 'time' = latest
  const [maxN, setMaxN] = useState(DEFAULT_COUNT) // lifted up — survives error remount
  const [elapsed, setElapsed] = useState(0)
  const [progress, setProgress] = useState(initialProgress(1000))
  const [cancelling, setCancelling] = useState(false)
  const timerRef = useRef(null)
  const streamRef = useRef(null) // { close } of the open event stream
  const jobRef = useRef(null) // id of the running job

  // Ask once which models the server can run (MiniLM may be missing). On failure the
  // picker stays fully enabled and the server answers 503 for a model it cannot run.
  useEffect(() => {
    let alive = true
    fetch(`${API_BASE}/api/health`)
      .then((r) => (r.ok ? r.json() : null))
      .then((h) => alive && setHealth(h))
      .catch(() => {})
    return () => {
      alive = false
    }
  }, [])
  const models = modelOptions(health)
  useEffect(() => {
    const ok = validModel(model, models)
    if (ok !== model) setModel(ok)
  }, [health]) // eslint-disable-line react-hooks/exhaustive-deps

  // Stop the timer and the event stream on unmount
  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current)
      streamRef.current?.close()
    }
  }, [])

  const startTimer = () => {
    setElapsed(0)
    timerRef.current = setInterval(() => setElapsed((p) => p + 1), 1000)
  }
  const stopTimer = () => {
    clearInterval(timerRef.current)
    timerRef.current = null
  }
  const endJob = () => {
    stopTimer()
    streamRef.current?.close()
    streamRef.current = null
    jobRef.current = null
    setCancelling(false)
  }

  // Start a job, then follow its progress over Server-Sent Events.
  const handleAnalyze = async ({ url, model, max_comments, order }) => {
    setState('loading')
    setError('')
    setResult(null)
    setProgress(initialProgress(max_comments))
    startTimer()

    try {
      const resp = await fetch(`${API_BASE}/api/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, model, max_comments, order }),
      })
      const data = await resp.json().catch(() => ({})) // error pages may not be JSON
      if (!resp.ok || !data.success) throw new Error(errorMessage(data, resp.status))

      jobRef.current = data.job_id
      const stream = followJob(`${API_BASE}${data.events_url}`, (name, d) =>
        setProgress((p) => reduceProgress(p, name, d)),
      )
      streamRef.current = stream
      const res = await stream.promise
      endJob()
      setResult(res)
      setState('results')
    } catch (err) {
      endJob()
      if (!err.cancelled) setError(err.message || 'Failed to connect to backend. Is the server running?')
      setState('idle')
    }
  }

  // Ask the server to stop; the stream then ends with 'cancelled'.
  const handleCancel = async () => {
    const id = jobRef.current
    setCancelling(true)
    try {
      if (id) await fetch(`${API_BASE}/api/jobs/${id}`, { method: 'DELETE' })
    } catch {
      endJob() // server unreachable: just leave the loading screen
      setState('idle')
    }
  }

  const handleReset = () => {
    endJob()
    setState('idle')
    setResult(null)
    setError('')
  }

  return (
    <>
      <Head>
        <title>SentiView — YouTube Comment Sentiment</title>
        <meta
          name="description"
          content="Paste a YouTube link and see how viewers feel: each comment is sorted into positive, negative or neutral. Works with English, Nepali, Hindi and mixed-language comments."
        />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <link rel="icon" href="/favicon.ico" />
      </Head>

      <div style={{ background: '#F5EDE3', minHeight: '100vh' }}>
        <a href="#main" className="skip-link">
          Skip to main content
        </a>

        {/* Fixed topbar */}
        <Topbar onReset={handleReset} inResults={state === 'results'} />

        {/* Pages */}
        {state === 'idle' && (
          <HeroPage
            onSubmit={handleAnalyze}
            loading={false}
            error={error}
            onDismissError={() => setError('')}
            model={model}
            setModel={setModel}
            models={models}
            order={order}
            setOrder={setOrder}
            maxN={maxN}
            setMaxN={setMaxN}
          />
        )}

        {state === 'loading' && (
          <main id="main" aria-busy="true">
            <p className="sr-only" role="status">
              Analyzing comments, please wait.
            </p>
            <LoadingAnimation
              progress={progress}
              elapsed={elapsed}
              onCancel={handleCancel}
              cancelling={cancelling}
            />
          </main>
        )}

        {state === 'results' && result && (
          <main id="main">
            <ResultsDashboard result={result} onReset={handleReset} apiBase={API_BASE} />
          </main>
        )}
      </div>
    </>
  )
}
