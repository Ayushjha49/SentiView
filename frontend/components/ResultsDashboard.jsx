/* ═══════════════════════════════════════════════════
   ResultsDashboard.jsx
   Full results view — verdict, chart, stats, comments.
   ═══════════════════════════════════════════════════ */

import SentimentChart from './SentimentChart'
import CommentList, { CommentRow } from './CommentList'
import { modelLabel } from '../lib/models.mjs'
import {
  verdictDisplay,
  basedOnText,
  confidenceText,
  formatCount,
  skippedParts,
  skippedTotal,
  summarySentence,
} from '../lib/results.mjs'

// color is the verdict word on bg: darker shades so it reaches 4.5:1.
const SC = {
  positive: {
    label: 'Positive',
    color: '#047857',
    bg: '#ECFDF5',
    border: '#A7F3D0',
    textDark: '#065F46',
  },
  negative: {
    label: 'Negative',
    color: '#B91C1C',
    bg: '#FEF2F2',
    border: '#FECACA',
    textDark: '#7F1D1D',
  },
  neutral: {
    label: 'Neutral',
    color: '#B45309',
    bg: '#FFFBEB',
    border: '#FDE68A',
    textDark: '#78350F',
  },
}

// A split verdict names no winner (lib/results.mjs verdictDisplay): neutral grey.
const MIXED_STYLE = {
  label: 'Mixed',
  color: '#374151',
  bg: '#F3F4F6',
  border: '#D1D5DB',
  textDark: '#374151',
}

/* ── Demo banner ────────────────────────────────── */
function DemoBanner() {
  return (
    <div
      role="status"
      style={{
        padding: '12px 16px',
        borderRadius: 12,
        background: '#FFFBEB',
        border: '1px solid #FDE68A',
        color: '#78350F',
        fontSize: 13,
        fontWeight: 600,
      }}
    >
      Demo mode: these results come from built-in sample comments, not from this video.
    </div>
  )
}

/* ── Partial-sample notice (backend: partial / stop_message) ── */
function PartialNotice({ message, analyzed }) {
  return (
    <div
      role="status"
      style={{
        padding: '12px 16px',
        borderRadius: 12,
        background: '#EFF6FF',
        border: '1px solid #BFDBFE',
        color: '#1E3A8A',
        fontSize: 13,
        lineHeight: 1.5,
      }}
    >
      <strong>Partial sample.</strong>{' '}
      {message || `Only ${analyzed.toLocaleString()} comments could be analyzed.`}
    </div>
  )
}

/* ── Video info + verdict hero ──────────────────── */
function VerdictHero({ result }) {
  const verdict = verdictDisplay(result)
  const cfg = verdict.kind === 'mixed' ? MIXED_STYLE : SC[verdict.kind]
  const strengthText = verdict.strengthText
  const summary = summarySentence(result)

  return (
    <section className="card results-card anim-u0" style={{ padding: 26 }} aria-label="Overall verdict">
      <div style={{ display: 'flex', gap: 22, flexWrap: 'wrap', alignItems: 'flex-start' }}>
        {/* Thumbnail */}
        {result.thumbnail ? (
          // eslint-disable-next-line @next/next/no-img-element -- small YouTube thumbnail; next/image comes with the next.config cleanup (Stage 7.8)
          <img
            src={result.thumbnail}
            alt=""
            style={{
              width: 108,
              height: 74,
              objectFit: 'cover',
              borderRadius: 10,
              flexShrink: 0,
              border: '1px solid #E4E3DB',
            }}
          />
        ) : (
          <div
            style={{
              width: 108,
              height: 74,
              borderRadius: 10,
              background: '#FF0000',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
            }}
          >
            <svg width="26" height="26" viewBox="0 0 24 24" fill="white">
              <path d="M8 5v14l11-7z" />
            </svg>
          </div>
        )}

        {/* Title + channel */}
        <div style={{ flex: 1, minWidth: 180 }}>
          <div className="label-caps" style={{ marginBottom: 6 }}>
            Analyzed Video
          </div>
          <h1 className="results-title">{result.video_title || 'YouTube video'}</h1>
          {result.channel && <div style={{ fontSize: 13, color: 'var(--ink-subtle)' }}>{result.channel}</div>}
        </div>

        {/* Verdict pill */}
        <div
          style={{
            padding: '18px 26px',
            borderRadius: 16,
            background: cfg.bg,
            border: `1.5px solid ${cfg.border}`,
            textAlign: 'center',
            flexShrink: 0,
            minWidth: 152,
          }}
        >
          <div className="label-caps" style={{ marginBottom: 7 }}>
            Overall Verdict
          </div>
          <div
            style={{
              fontSize: 26,
              fontWeight: 800,
              color: cfg.color,
              letterSpacing: '-0.03em',
              lineHeight: 1,
            }}
          >
            {cfg.label}
          </div>
          <div
            style={{
              fontSize: 12.5,
              fontWeight: 600,
              color: cfg.textDark,
              marginTop: 6,
            }}
          >
            {strengthText}
          </div>
        </div>
      </div>
      {summary && (
        <p
          style={{
            margin: '18px 0 0',
            paddingTop: 16,
            borderTop: '1px solid var(--line-soft)',
            fontSize: 15,
            lineHeight: 1.5,
            color: 'var(--ink-soft)',
          }}
        >
          {summary}
        </p>
      )}
    </section>
  )
}

/* ── Stats card ─────────────────────────────────── */
function StatTile({ label, value, children, wide }) {
  return (
    <div className="stat-tile" style={wide ? { gridColumn: '1 / -1' } : undefined}>
      <div className="label-caps" style={{ marginBottom: 4 }}>
        {label}
      </div>
      <div className="stat-value">{value}</div>
      {children}
    </div>
  )
}

function StatsCard({ result }) {
  const skipped = result.skipped || {}
  const nSkipped = skippedTotal(skipped)
  const reasons = skippedParts(skipped)

  return (
    <section className="card results-card anim-u2" style={{ padding: 26 }} aria-labelledby="stats-heading">
      <h2 id="stats-heading" className="section-title">
        Analysis stats
      </h2>
      <p style={{ margin: '3px 0 16px', fontSize: 13.5, color: 'var(--ink-soft)' }}>
        {basedOnText(result.analyzed_count, result.total_comments_video)}
      </p>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(120px, 1fr))', gap: 10 }}>
        <StatTile label="Analyzed" value={formatCount(result.analyzed_count)} />
        <StatTile label="Model" value={modelLabel(result)} />
        <StatTile label="Skipped" value={formatCount(nSkipped)} wide>
          <ul className="stat-note">
            {reasons.length ? reasons.map((r) => <li key={r}>{r}</li>) : <li>None</li>}
          </ul>
        </StatTile>
      </div>

      <details className="details-box">
        <summary>Details</summary>
        <dl>
          <div>
            <dt>Time taken (fetching and labeling)</dt>
            <dd>{Number(result.processing_time_s || 0).toFixed(1)} s</dd>
          </div>
          <div>
            <dt>How sure the model was, on average (not a measure of accuracy)</dt>
            <dd>{confidenceText(result.mean_model_confidence)}</dd>
          </div>
        </dl>
      </details>
    </section>
  )
}

/* ── Example comments (no per-comment results, e.g. the demo) ── */
function ExampleComments({ top_positive, top_negative }) {
  const rows = [
    ...(top_positive || []).slice(0, 3).map((text) => ({ text, label: 'positive' })),
    ...(top_negative || []).slice(0, 3).map((text) => ({ text, label: 'negative' })),
  ]
  if (!rows.length) return null
  return (
    <section className="card results-card anim-u3" style={{ padding: 26 }} aria-labelledby="examples-heading">
      <h2 id="examples-heading" className="section-title">
        Example comments
      </h2>
      <p style={{ margin: '4px 0 14px', fontSize: 13.5, color: 'var(--ink-subtle)', lineHeight: 1.5 }}>
        Labels are automatic and can be wrong, especially for jokes, sarcasm and slang.
      </p>
      <ul className="comment-list">
        {rows.map((r, i) => (
          <CommentRow key={i} text={r.text} label={r.label} />
        ))}
      </ul>
    </section>
  )
}

/* ── Main export ────────────────────────────────── */
export default function ResultsDashboard({ result, onReset, apiBase }) {
  const { distribution, top_positive, top_negative } = result

  return (
    <div
      className="results-page"
      style={{
        maxWidth: 900,
        margin: '0 auto',
        padding: '90px 20px 80px',
        display: 'flex',
        flexDirection: 'column',
        gap: 18,
      }}
    >
      {result.is_demo && <DemoBanner />}
      {result.partial && <PartialNotice message={result.stop_message} analyzed={result.analyzed_count} />}

      {/* Verdict hero */}
      <VerdictHero result={result} />

      {/* Two-column: chart + stats */}
      <div className="results-grid anim-u1">
        <SentimentChart distribution={distribution} analyzedCount={result.analyzed_count} />
        <StatsCard result={result} />
      </div>

      {/* Comments: every analyzed comment when the server kept them (job_id), else examples */}
      {result.job_id ? (
        <CommentList apiBase={apiBase} jobId={result.job_id} />
      ) : (
        <ExampleComments top_positive={top_positive} top_negative={top_negative} />
      )}

      {/* Reset CTA */}
      <div className="anim-u4" style={{ textAlign: 'center', paddingTop: 6 }}>
        <button className="btn-primary" onClick={onReset} style={{ padding: '14px 32px', fontSize: 14 }}>
          ← Analyze another video
        </button>
        <p style={{ fontSize: 12.5, color: 'var(--ink-subtle)', marginTop: 14 }}>
          Model: {modelLabel(result)}
        </p>
      </div>
    </div>
  )
}
