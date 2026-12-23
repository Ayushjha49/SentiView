/* ═══════════════════════════════════════════════════
   LoadingAnimation.jsx
   Live progress while the backend runs: steps, counts and a bar
   driven by the job's Server-Sent Events (lib/jobs.mjs).
   ═══════════════════════════════════════════════════ */

import { progressView } from '../lib/jobs.mjs'

/* ── Checkmark icon ─────────────────────────────── */
function CheckIcon() {
  return (
    <svg
      width="11"
      height="11"
      viewBox="0 0 11 11"
      fill="none"
      style={{ animation: 'sv-checkpop 0.35s cubic-bezier(0.16,1,0.3,1) both' }}
    >
      <path
        d="M2 5.5l2.5 2.5L9 3"
        stroke="white"
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

/* ── Individual step row ────────────────────────── */
function StepRow({ label, detail, status, isLast }) {
  const done = status === 'done'
  const active = status === 'active'

  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 14,
        padding: '13px 22px',
        borderBottom: isLast ? 'none' : '1px solid #F1F5F9',
        background: active ? '#FAFAF8' : 'transparent',
        transition: 'background 0.3s',
      }}
    >
      {/* Circle status */}
      <div
        style={{
          width: 26,
          height: 26,
          borderRadius: '50%',
          flexShrink: 0,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          background: done ? '#0F172A' : active ? 'transparent' : '#F1F5F9',
          border: active ? '1.5px solid #E2E8F0' : 'none',
          transition: 'background 0.3s, border 0.3s',
        }}
      >
        {done && <CheckIcon />}
        {active && (
          <span
            style={{
              width: 7,
              height: 7,
              borderRadius: '50%',
              background: '#CBD5E1',
              animation: 'sv-pulse-dot 1.2s ease-in-out infinite',
            }}
          />
        )}
        {!done && !active && (
          <span
            style={{
              width: 5,
              height: 5,
              borderRadius: '50%',
              background: '#E2E8F0',
            }}
          />
        )}
      </div>

      {/* Label */}
      <span
        style={{
          flex: 1,
          fontSize: 13.5,
          fontWeight: done ? 600 : active ? 500 : 400,
          color: done ? '#0F172A' : active ? '#334155' : 'var(--ink-subtle)',
          transition: 'color 0.3s, font-weight 0.2s',
        }}
      >
        {label}
        {detail && (
          <span
            className="tabular"
            style={{ display: 'block', fontSize: 12, color: 'var(--ink-subtle)', fontWeight: 400 }}
          >
            {detail}
          </span>
        )}
      </span>

      {/* Done tick */}
      {done && (
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none" style={{ flexShrink: 0 }}>
          <path
            d="M2.5 7l3 3 6-6"
            stroke="#059669"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      )}
    </div>
  )
}

/* ── Main export ────────────────────────────────── */
export default function LoadingAnimation({ progress, elapsed, onCancel, cancelling }) {
  const { percent, steps } = progressView(progress)

  return (
    <div
      style={{
        minHeight: '100vh',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '110px 20px 80px',
      }}
    >
      <div style={{ width: '100%', maxWidth: 440, textAlign: 'center' }}>
        {/* Spinner */}
        <div
          aria-hidden="true"
          style={{
            width: 52,
            height: 52,
            margin: '0 auto 28px',
            border: '3px solid #E4E3DB',
            borderTopColor: '#0F172A',
            borderRadius: '50%',
            animation: 'sv-spin 0.9s linear infinite',
          }}
        />

        {/* Heading */}
        <h1
          style={{
            fontSize: 24,
            fontWeight: 800,
            letterSpacing: '-0.02em',
            color: '#0F172A',
            marginBottom: 6,
            lineHeight: 1.2,
          }}
        >
          Analyzing comments…
        </h1>
        <p
          style={{
            fontSize: 13.5,
            color: 'var(--ink-subtle)',
            marginBottom: 22,
            lineHeight: 1.55,
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
          }}
        >
          {progress.title || 'Connecting to YouTube…'}
        </p>

        {/* Progress bar */}
        <div
          role="progressbar"
          aria-label="Analysis progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
          style={{ height: 6, background: '#E4E3DB', borderRadius: 99, overflow: 'hidden', marginBottom: 18 }}
        >
          <div
            style={{
              width: `${percent}%`,
              height: '100%',
              background: '#0F172A',
              borderRadius: 99,
              transition: 'width 0.4s ease',
            }}
          />
        </div>

        {/* Step card */}
        <div className="card" style={{ textAlign: 'left', overflow: 'hidden', marginBottom: 18 }}>
          {steps.map((step, i) => (
            <StepRow
              key={step.label}
              label={step.label}
              detail={step.detail}
              status={step.status}
              isLast={i === steps.length - 1}
            />
          ))}
        </div>

        {/* Elapsed + cancel */}
        <p className="tabular" style={{ fontSize: 12.5, color: 'var(--ink-subtle)', marginBottom: 14 }}>
          {elapsed}s elapsed
        </p>
        {onCancel && (
          <button
            type="button"
            className="btn-ghost"
            onClick={onCancel}
            disabled={cancelling}
            style={{ fontSize: 13, fontWeight: 600, color: '#475569', padding: '8px 14px' }}
          >
            {cancelling ? 'Canceling…' : 'Cancel'}
          </button>
        )}
      </div>
    </div>
  )
}
