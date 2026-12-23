/* ═══════════════════════════════════════════════════
   pages/index.js — SentiView landing, loading and results screens.
   Cream and navy, Plus Jakarta Sans. A short form (link, example videos,
   Top/Latest, model, how many), then "How it works"; footer on every screen.
   ═══════════════════════════════════════════════════ */

import { useState, useEffect, useRef } from 'react'
import Head from 'next/head'
import LoadingAnimation from '../components/LoadingAnimation'
import ResultsDashboard from '../components/ResultsDashboard'
import EXAMPLES from '../lib/examples'
import { checkUrl, submitProblem } from '../lib/youtube.mjs'
import {
  LIMITATIONS,
  README_URL,
  REPO_URL,
  SCORES,
  SCORE_NOTE,
  scoreWidth,
  stepsFor,
} from '../lib/landing.mjs'
import { followJob, initialProgress, reduceProgress } from '../lib/jobs.mjs'
import { DEFAULT_MODEL, modelHelp, modelOptions, validModel } from '../lib/models.mjs'
import {
  DEFAULT_COUNT,
  STEP,
  clampCount,
  countForType,
  estimateText,
  sampleLimits,
  serverMax,
} from '../lib/sample.mjs'

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

/* ─── Topbar ─────────────────────────────────────── */
function Logo() {
  return (
    <>
      <span className="logo-mark" aria-hidden="true">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="white">
          <path d="M8 5.5v13l11-6.5z" />
        </svg>
      </span>
      <span style={{ display: 'block', textAlign: 'left' }}>
        <span className="logo-name">SentiView</span>
        <span className="logo-tagline">YouTube comment mood</span>
      </span>
    </>
  )
}

function GitHubLink({ className = 'nav-link' }) {
  return (
    <a className={className} href={REPO_URL} target="_blank" rel="noopener noreferrer">
      GitHub<span className="sr-only"> (opens in a new tab)</span>
    </a>
  )
}

function Topbar({ onReset, inResults, onLanding }) {
  return (
    <header className="topbar">
      <div className="topbar-inner">
        {inResults ? (
          <button className="btn-ghost logo" onClick={onReset} aria-label="SentiView, back to search">
            <Logo />
          </button>
        ) : (
          <div className="logo">
            <Logo />
          </div>
        )}

        <nav aria-label="Site" className="nav">
          {inResults && (
            <button className="btn-ghost nav-link" onClick={onReset}>
              <span aria-hidden="true">←</span> New search
            </button>
          )}
          {onLanding && (
            <a className="nav-link" href="#how-it-works">
              How it works
            </a>
          )}
          <GitHubLink />
        </nav>
      </div>
    </header>
  )
}

/* ─── Footer (every screen) ──────────────────────── */
function SiteFooter() {
  return (
    <footer className="site-footer">
      <p>Started as a college team project. Rebuilt and maintained by Ayush Jha.</p>
      <p>
        <GitHubLink className="footer-link" /> <span aria-hidden="true">·</span> Not affiliated with YouTube.
      </p>
    </footer>
  )
}

/* ─── Error banner ───────────────────────────────── */
function ErrorBanner({ message, onDismiss }) {
  return (
    <div
      role="alert"
      style={{
        width: '100%',
        maxWidth: 680,
        marginBottom: 14,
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
// 1,200 "most relevant" comments; Latest goes up to the server's maximum
// (/api/health max_comments: 20,000 locally, lower online). Limits and the time
// estimate live in lib/sample.mjs. Default 1,000 comments.
const SAMPLE_TYPES = [
  { id: 'relevance', title: 'Top', help: 'The comments YouTube shows first.' },
  { id: 'time', title: 'Latest', help: 'The newest comments first.' },
]

const fmt = (n) => n.toLocaleString('en-US')

/* A compact two-option control: radio inputs styled as a segmented row. The
   selected option has a dark border, a light tint and a check mark. */
function Choice({ legend, name, options, value, onChange, help }) {
  const helpId = `${name}-help`
  return (
    <fieldset className="choice">
      <legend className="label-caps">{legend}</legend>
      <div className="choice-row">
        {options.map((opt) => (
          <label
            key={opt.id}
            className={`choice-opt${value === opt.id ? ' is-on' : ''}${opt.disabled ? ' is-off' : ''}`}
            title={opt.note || undefined}
          >
            <input
              type="radio"
              name={name}
              value={opt.id}
              checked={value === opt.id}
              disabled={opt.disabled}
              onChange={() => onChange(opt.id)}
              aria-describedby={helpId}
              className="sr-only"
            />
            <svg className="choice-check" width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
              <path
                d="M3 7.4l2.6 2.6L11 4.4"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            {opt.title}
          </label>
        ))}
      </div>
      <p id={helpId} className="choice-help">
        {help}
      </p>
    </fieldset>
  )
}

/* ─── Search form card ───────────────────────────── */
function SearchForm({
  onSubmit,
  loading,
  model,
  setModel,
  models,
  order,
  setOrder,
  maxN,
  setMaxN,
  limitsTable,
}) {
  const [url, setUrl] = useState('')
  const [touched, setTouched] = useState(false) // show "invalid" only after a pause or blur
  const [problem, setProblem] = useState('') // shown after clicking Analyze with a bad link
  const [typed, setTyped] = useState(String(maxN)) // number box text; corrected on blur
  const inputRef = useRef(null)
  const sliderRef = useRef(null)

  useEffect(() => {
    const t = setTimeout(() => inputRef.current?.focus(), 300)
    return () => clearTimeout(t)
  }, [])

  // Don't flag a link as wrong while it is still being typed.
  useEffect(() => {
    setProblem('')
    if (!url) {
      setTouched(false)
      return
    }
    const t = setTimeout(() => setTouched(true), 700)
    return () => clearTimeout(t)
  }, [url])

  const check = checkUrl(url)
  const limits = limitsTable[order] || limitsTable.relevance
  const estimate = estimateText(maxN, model)
  const modelOpt = models.find((m) => m.id === model)
  const sampleOpt = SAMPLE_TYPES.find((t) => t.id === order) || SAMPLE_TYPES[0]

  // Slider and type changes update the number box.
  useEffect(() => setTyped(String(maxN)), [maxN])

  // While typing, follow the slider only for numbers that are already valid;
  // anything else is corrected on blur (or on submit).
  const onType = (text) => {
    setTyped(text)
    const n = Number(text)
    if (text.trim() !== '' && clampCount(n, order, limitsTable) === n) setMaxN(n)
  }
  const commitTyped = () => {
    const n = clampCount(typed, order, limitsTable)
    setMaxN(n)
    setTyped(String(n))
    return n
  }

  const submit = (e) => {
    e?.preventDefault()
    if (loading) return
    const why = submitProblem(url)
    if (why) {
      setProblem(why)
      setTouched(true)
      inputRef.current?.focus()
      return
    }
    onSubmit({ url: url.trim(), model, max_comments: commitTyped(), order })
  }

  const pickSample = (id) => {
    setOrder(id)
    setMaxN(countForType(clampCount(typed, order, limitsTable), id, limitsTable))
  }

  // Only on request: Top -> Latest, same number, focus on the slider.
  const switchToLatest = () => {
    pickSample('time')
    setTimeout(() => sliderRef.current?.focus(), 0)
  }

  const pickExample = (ex) => {
    setUrl(`https://www.youtube.com/watch?v=${ex.id}`)
    setTouched(true)
    inputRef.current?.focus()
  }

  const showBad = Boolean(problem) || (check.state === 'invalid' && touched)
  const msg = problem
    ? { tone: 'bad', text: problem }
    : check.state === 'valid'
      ? { tone: 'good', text: check.message }
      : check.state === 'invalid' && touched
        ? { tone: 'bad', text: check.message }
        : { tone: 'hint', text: 'Works with youtube.com, youtu.be, Shorts and live links.' }

  return (
    <div className="form-wrap anim-u2">
      <form className="card search-card" onSubmit={submit} noValidate aria-label="Analyze a YouTube video">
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
              aria-invalid={showBad ? 'true' : 'false'}
              aria-describedby="video-url-msg"
              style={{
                paddingRight: url ? 40 : 14,
                borderColor: showBad ? 'var(--negative)' : undefined,
              }}
            />
            {url && (
              <button
                type="button"
                className="btn-ghost clear-btn"
                onClick={() => {
                  setUrl('')
                  inputRef.current?.focus()
                }}
                aria-label="Clear link"
              >
                <span aria-hidden="true">×</span>
              </button>
            )}
          </div>

          <button type="submit" className="btn-primary analyze-btn" disabled={loading}>
            {loading ? (
              'Analyzing…'
            ) : (
              <>
                Analyze <span aria-hidden="true">→</span>
              </>
            )}
          </button>
        </div>

        {/* URL check: as you type, and after clicking Analyze */}
        <p id="video-url-msg" className={`url-msg is-${msg.tone}`} aria-live="polite">
          {msg.tone !== 'hint' && <span aria-hidden="true">{msg.tone === 'good' ? '✓ ' : '! '}</span>}
          {msg.text}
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

        {/* Which comments + model, side by side on desktop */}
        <div className="choice-grid">
          <Choice
            legend="Which comments?"
            name="sample-type"
            options={SAMPLE_TYPES}
            value={order}
            onChange={pickSample}
            help={sampleOpt.help}
          />
          <Choice
            legend="Model"
            name="model"
            options={models.map((m) => ({ ...m, title: m.label }))}
            value={model}
            onChange={setModel}
            help={modelHelp(models)}
          />
        </div>

        {/* How many: slider and number box stay in sync */}
        <div className="count-group">
          <div className="count-head">
            <label htmlFor="count-slider" className="label-caps">
              How many comments?
            </label>
            <label className="count-box">
              <span className="sr-only">
                Number of comments, {fmt(limits.min)} to {fmt(limits.max)}
              </span>
              <input
                type="number"
                className="tabular"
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
          <input
            id="count-slider"
            ref={sliderRef}
            type="range"
            min={limits.min}
            max={limits.max}
            step={STEP}
            value={maxN}
            onChange={(e) => setMaxN(Number(e.target.value))}
            aria-valuetext={`${fmt(maxN)} comments`}
            aria-describedby="count-estimate"
          />
          <div className="range-ends tabular" aria-hidden="true">
            <span>{fmt(limits.min)}</span>
            <span>{fmt(limits.max)}</span>
          </div>
          <p id="count-estimate" className="count-estimate tabular" aria-live="polite">
            {estimate.time}
            {modelOpt ? ` with ${modelOpt.label}` : ''}.{estimate.hint ? ` ${estimate.hint}` : ''}
          </p>
          {order === 'relevance' ? (
            <p className="count-note">
              YouTube only shares about 1,200 top comments.
              {limitsTable.time.max > limitsTable.relevance.max && (
                <>
                  {' '}
                  <button type="button" className="link-btn" onClick={switchToLatest}>
                    Switch to Latest for up to {fmt(limitsTable.time.max)}
                  </button>
                </>
              )}
            </p>
          ) : (
            <p className="count-note">
              Tip: sort the results by Most liked to see the most popular of these comments.
            </p>
          )}
        </div>
      </form>
      <p className="form-foot">Free, no sign-up</p>
    </div>
  )
}

/* ─── How it works (below the form) ──────────────── */
function HowItWorks({ maxLatest }) {
  return (
    <section id="how-it-works" className="how" aria-labelledby="how-heading">
      <h2 id="how-heading" className="how-title">
        How it works
      </h2>
      <ol className="how-steps">
        {stepsFor(maxLatest).map((step, i) => (
          <li key={step.title}>
            <span className="how-num" aria-hidden="true">
              {i + 1}
            </span>
            <h3>{step.title}</h3>
            <p>{step.text}</p>
          </li>
        ))}
      </ol>

      <div className="how-cols">
        <section className="card how-card" aria-labelledby="scores-heading">
          <h3 id="scores-heading">How good is it?</h3>
          <ul className="score-list">
            {SCORES.map((s) => (
              <li key={s.name}>
                <span className="score-name">{s.name}</span>
                <span className="score-track" aria-hidden="true">
                  <span
                    className={`score-fill${s.main ? ' is-main' : ''}`}
                    style={{ width: scoreWidth(s.score) }}
                  />
                </span>
                <span className="score-value tabular">{s.score.toFixed(3)}</span>
              </li>
            ))}
          </ul>
          <div className="score-scale tabular" aria-hidden="true">
            <span>0</span>
            <span>1</span>
          </div>
          <p className="how-note">{SCORE_NOTE}</p>
        </section>

        <section className="card how-card" aria-labelledby="limits-heading">
          <h3 id="limits-heading">What it can’t do yet</h3>
          <ul className="limit-list">
            {LIMITATIONS.map((t) => (
              <li key={t}>{t}</li>
            ))}
          </ul>
          <p className="how-note">
            <a href={README_URL} target="_blank" rel="noopener noreferrer" className="text-link">
              Read the full results<span className="sr-only"> (opens in a new tab)</span>
            </a>
          </p>
        </section>
      </div>
    </section>
  )
}

/* ─── Idle / hero page ───────────────────────────── */
function HeroPage({ onSubmit, loading, error, onDismissError, ...formProps }) {
  return (
    <main id="main" className="hero">
      <div className="hero-top">
        <h1 className="hero-title anim-u1">See how viewers feel about a YouTube video</h1>
        <p className="hero-sub anim-u1">
          Paste a link and SentiView sorts the comments into positive, negative and neutral. Works with
          English, plus Nepali and Hindi typed in English letters.
        </p>

        {error && <ErrorBanner message={error} onDismiss={onDismissError} />}

        <SearchForm onSubmit={onSubmit} loading={loading} {...formProps} />
      </div>
      <HowItWorks maxLatest={formProps.limitsTable.time.max} />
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
  // The server's comment maximum (lower online): slider, number box and texts follow it.
  const limitsTable = sampleLimits(serverMax(health))
  useEffect(() => {
    const ok = validModel(model, models)
    if (ok !== model) setModel(ok)
    setMaxN((n) => countForType(n, order, limitsTable))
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
          content="See how viewers feel about a YouTube video. Paste a link and SentiView sorts the comments into positive, negative and neutral, in English and in Nepali and Hindi typed in English letters."
        />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <link rel="icon" href="/icon.svg" type="image/svg+xml" />
      </Head>

      <div className="page">
        <a href="#main" className="skip-link">
          Skip to main content
        </a>

        {/* Fixed topbar */}
        <Topbar onReset={handleReset} inResults={state === 'results'} onLanding={state === 'idle'} />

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
            limitsTable={limitsTable}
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

        <SiteFooter />
      </div>
    </>
  )
}
