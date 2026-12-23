/* ═══════════════════════════════════════════════════
   SentimentChart.jsx
   Share of each label as horizontal bars. Each bar is
   named and has its percentage, so no legend is needed.
   ═══════════════════════════════════════════════════ */

import { useState, useEffect } from 'react'
import { formatCount } from '../lib/results.mjs'

const BARS = [
  { key: 'positive', label: 'Positive', color: '#059669', bg: '#D1FAE5' },
  { key: 'negative', label: 'Negative', color: '#DC2626', bg: '#FEE2E2' },
  { key: 'neutral', label: 'Neutral', color: '#D97706', bg: '#FEF3C7' },
]

/* ── Horizontal animated bar ─────────────────────── */
function HBar({ label, value, color, bg, delay }) {
  const [width, setWidth] = useState(0)

  useEffect(() => {
    const t = setTimeout(() => setWidth(value), 120 + delay)
    return () => clearTimeout(t)
  }, [value, delay])

  return (
    <li style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
      <div style={{ width: 80, flexShrink: 0 }}>
        <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--ink-soft)', marginBottom: 2 }}>
          {label}
        </div>
        <div
          className="font-mono"
          style={{ fontSize: 14, fontWeight: 700, color: 'var(--ink)', letterSpacing: '-0.02em' }}
        >
          {value.toFixed(1)}%
        </div>
      </div>

      <div
        aria-hidden="true"
        style={{
          flex: 1,
          height: 36,
          background: bg,
          borderRadius: 10,
          overflow: 'hidden',
          position: 'relative',
        }}
      >
        <div
          style={{
            position: 'absolute',
            left: 0,
            top: 0,
            bottom: 0,
            width: `${width}%`,
            background: color,
            borderRadius: 10,
            opacity: 0.78,
            transition: `width 1.1s cubic-bezier(0.16,1,0.3,1) ${delay}ms`,
          }}
        />
      </div>
    </li>
  )
}

/* ── Main export ────────────────────────────────── */
export default function SentimentChart({ distribution, analyzedCount }) {
  return (
    <section className="card results-card" style={{ padding: 26 }} aria-labelledby="distribution-heading">
      <h2 id="distribution-heading" className="section-title">
        Sentiment distribution
      </h2>
      <p style={{ margin: '3px 0 20px', fontSize: 12.5, color: 'var(--ink-subtle)' }}>
        Share of analyzed comments{analyzedCount ? ` (${formatCount(analyzedCount)})` : ''}
      </p>

      <ul
        style={{
          listStyle: 'none',
          margin: 0,
          padding: 0,
          display: 'flex',
          flexDirection: 'column',
          gap: 16,
        }}
      >
        {BARS.map((bar, i) => (
          <HBar
            key={bar.key}
            label={bar.label}
            value={Number(distribution?.[bar.key] || 0)}
            color={bar.color}
            bg={bar.bg}
            delay={i * 160}
          />
        ))}
      </ul>
    </section>
  )
}
