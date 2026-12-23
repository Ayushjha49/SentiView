/* ═══════════════════════════════════════════════════
   CommentList.jsx
   Every analysed comment with the model's label, from
   GET /api/jobs/{job_id}/comments (10 at a time).
   Comment text is rendered as plain text only.
   ═══════════════════════════════════════════════════ */

import { useCallback, useEffect, useRef, useState } from 'react'
import {
  COMMENT_FILTERS,
  COMMENT_SORTS,
  DEFAULT_SORT,
  LABEL_NAMES,
  commentsErrorState,
  commentsUrl,
  filterButtonLabel,
  latestOnly,
  likesText,
  shownText,
} from '../lib/results.mjs'

export const LABEL_STYLE = {
  positive: { color: 'var(--positive-dark)', bg: 'var(--positive-bg)', line: 'var(--positive-line)' },
  negative: { color: 'var(--negative-dark)', bg: 'var(--negative-bg)', line: 'var(--negative-line)' },
  neutral: { color: 'var(--neutral-dark)', bg: 'var(--neutral-bg)', line: 'var(--neutral-line)' },
}

/* Coloured label that always carries the word, so colour is never the only cue. */
export function LabelBadge({ label }) {
  const s = LABEL_STYLE[label] || LABEL_STYLE.neutral
  return (
    <span
      style={{
        display: 'inline-block',
        padding: '2px 9px',
        borderRadius: 30,
        background: s.bg,
        border: `1px solid ${s.line}`,
        color: s.color,
        fontSize: 12,
        fontWeight: 700,
        whiteSpace: 'nowrap',
      }}
    >
      {LABEL_NAMES[label] || label}
    </span>
  )
}

/* One comment: plain text (React escapes it; never inserted as HTML). */
export function CommentRow({ text, label, likes }) {
  return (
    <li className="comment-row">
      <p
        style={{
          margin: 0,
          fontSize: 14,
          lineHeight: 1.55,
          color: 'var(--ink-soft)',
          whiteSpace: 'pre-line',
          overflowWrap: 'anywhere',
        }}
      >
        {text}
      </p>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 8, flexWrap: 'wrap' }}>
        <LabelBadge label={label} />
        {likes !== undefined && (
          <span style={{ fontSize: 12.5, color: 'var(--ink-subtle)' }}>{likesText(likes)}</span>
        )}
      </div>
    </li>
  )
}

function Message({ children, action }) {
  return (
    <div
      role="status"
      style={{
        padding: '14px 16px',
        borderRadius: 12,
        background: 'var(--surface)',
        border: '1px solid var(--line-soft)',
        color: 'var(--ink-soft)',
        fontSize: 14,
        lineHeight: 1.5,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 12,
        flexWrap: 'wrap',
      }}
    >
      <span>{children}</span>
      {action}
    </div>
  )
}

export default function CommentList({ apiBase, jobId }) {
  const [filter, setFilter] = useState('all')
  const [sort, setSort] = useState(DEFAULT_SORT)
  const [items, setItems] = useState([])
  const [total, setTotal] = useState(undefined)
  const [loadedFor, setLoadedFor] = useState('') // `${filter}|${sort}` the items and total belong to
  const [page, setPage] = useState(0) // last page loaded
  const [status, setStatus] = useState('loading') // loading | ready | error | expired
  const [moreState, setMoreState] = useState('idle') // idle | loading | error
  const [message, setMessage] = useState('')
  const gate = useRef(latestOnly())
  const abortRef = useRef(null)

  const load = useCallback(
    async (nextPage) => {
      const token = gate.current.next() // a newer request makes this one's answer stale
      abortRef.current?.abort()
      const ctrl = new AbortController()
      abortRef.current = ctrl
      const first = nextPage === 1
      if (first) setStatus('loading')
      else setMoreState('loading')
      try {
        const r = await fetch(commentsUrl(apiBase, jobId, { page: nextPage, label: filter, sort }), {
          signal: ctrl.signal,
        })
        if (!gate.current.isCurrent(token)) return
        if (!r.ok) throw Object.assign(new Error('http'), { status: r.status })
        const data = await r.json()
        if (!gate.current.isCurrent(token)) return
        setItems((prev) => (first ? data.items : [...prev, ...data.items]))
        setTotal(data.total)
        setLoadedFor(`${filter}|${sort}`)
        setPage(nextPage)
        setStatus('ready')
        setMoreState('idle')
      } catch (e) {
        if (e.name === 'AbortError' || !gate.current.isCurrent(token)) return
        const err = commentsErrorState(e.status || 0)
        setMessage(err.message)
        if (err.kind === 'expired') setStatus('expired')
        else if (first) setStatus('error')
        else setMoreState('error')
      }
    },
    [apiBase, jobId, filter, sort],
  )

  // New filter or sort: start again from page 1 (late answers for the old one are ignored).
  useEffect(() => {
    setItems([])
    setPage(0)
    setMoreState('idle')
    load(1)
    return () => abortRef.current?.abort()
  }, [load])

  // Right after a filter or sort change the old items and total are still in state for one
  // render: show them only if they belong to the current choice (no stale count or rows).
  const ready = status === 'ready' && loadedFor === `${filter}|${sort}`
  const shownStatus = status === 'ready' && !ready ? 'loading' : status
  const hasMore = ready && items.length < (total || 0)
  const filterName = COMMENT_FILTERS.find((f) => f.id === filter)?.name || 'All'

  return (
    <section className="card anim-u3" style={{ padding: 26 }} aria-labelledby="comments-heading">
      <h2 id="comments-heading" className="section-title">
        How the model labelled each comment
      </h2>
      <p style={{ margin: '4px 0 18px', fontSize: 13.5, color: 'var(--ink-subtle)', lineHeight: 1.5 }}>
        Labels are automatic and can be wrong, especially for jokes, sarcasm and slang.
      </p>

      <div className="comment-controls">
        <div role="group" aria-label="Show comments labelled" className="filter-row">
          {COMMENT_FILTERS.map((f) => {
            const on = filter === f.id
            return (
              <button
                key={f.id}
                type="button"
                className="filter-btn"
                aria-pressed={on}
                onClick={() => setFilter(f.id)}
              >
                {filterButtonLabel(f.name, ready ? total : undefined, on)}
              </button>
            )
          })}
        </div>
        <label className="sort-label">
          <span>Sort</span>
          <select value={sort} onChange={(e) => setSort(e.target.value)} className="sort-select">
            {COMMENT_SORTS.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div aria-live="polite" aria-busy={shownStatus === 'loading'} style={{ marginTop: 16 }}>
        {shownStatus === 'loading' && <Message>Loading comments…</Message>}
        {shownStatus === 'expired' && <Message>{message}</Message>}
        {shownStatus === 'error' && (
          <Message
            action={
              <button type="button" className="btn-secondary" onClick={() => load(1)}>
                Try again
              </button>
            }
          >
            {message}
          </Message>
        )}
        {ready && total === 0 && (
          <Message>
            {filter === 'all'
              ? 'No comments to show.'
              : `No comments were labelled ${filterName.toLowerCase()}.`}
          </Message>
        )}
        {ready && items.length > 0 && (
          <>
            <ul className="comment-list">
              {items.map((c) => (
                <CommentRow key={c.index} text={c.text} label={c.label} likes={c.likes} />
              ))}
            </ul>
            <div className="comment-footer">
              <span style={{ fontSize: 13, color: 'var(--ink-subtle)' }}>
                {shownText(items.length, total)}
              </span>
              {moreState === 'error' && (
                <span role="alert" style={{ fontSize: 13, color: 'var(--negative-text)' }}>
                  {message}
                </span>
              )}
              {hasMore && (
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => load(page + 1)}
                  disabled={moreState === 'loading'}
                >
                  {moreState === 'loading' ? 'Loading…' : moreState === 'error' ? 'Try again' : 'Show more'}
                </button>
              )}
            </div>
          </>
        )}
      </div>
    </section>
  )
}
