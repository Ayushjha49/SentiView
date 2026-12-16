/* ═══════════════════════════════════════════════════
   lib/jobs.mjs — follow a backend analysis job over Server-Sent Events.
   Events: started, fetched, classified, then done | failed | cancelled.
   No React here, so it is unit-tested with `node --test`.
   ═══════════════════════════════════════════════════ */

export const PROGRESS_EVENTS = ['started', 'fetched', 'classified']

export class JobError extends Error {
  constructor(message, { cancelled = false, status = 0 } = {}) {
    super(message)
    this.cancelled = cancelled
    this.status = status
  }
}

const parse = (e) => {
  try {
    return JSON.parse(e.data)
  } catch {
    return {}
  }
}

/**
 * Open the job's event stream. onEvent(name, data) gets every progress event.
 * Returns { promise, close }: promise resolves with the result on 'done' and
 * rejects with a JobError on 'failed', 'cancelled' or a lost connection.
 * While the connection is only interrupted, the browser reconnects by itself
 * and the server replays the missed events (Last-Event-ID).
 */
export function followJob(eventsUrl, onEvent, EventSourceImpl = globalThis.EventSource) {
  let es
  const promise = new Promise((resolve, reject) => {
    if (!EventSourceImpl) {
      reject(new JobError('This browser cannot show live progress (no EventSource).'))
      return
    }
    es = new EventSourceImpl(eventsUrl)
    for (const name of PROGRESS_EVENTS) es.addEventListener(name, (e) => onEvent(name, parse(e)))
    es.addEventListener('done', (e) => {
      es.close()
      resolve(parse(e))
    })
    es.addEventListener('failed', (e) => {
      es.close()
      const d = parse(e)
      reject(new JobError(typeof d.error === 'string' ? d.error : 'Analysis failed.', { status: d.status }))
    })
    es.addEventListener('cancelled', () => {
      es.close()
      reject(new JobError('Analysis cancelled.', { cancelled: true }))
    })
    // Connection-level error. CLOSED = the browser gave up (e.g. the job expired
    // or the server restarted); otherwise it is reconnecting.
    es.addEventListener('error', () => {
      if (es.readyState === 2) reject(new JobError('Lost the connection to the server.'))
    })
  })
  return { promise, close: () => es?.close() }
}

/** Fold one event into the progress state shown on the loading screen. */
export function reduceProgress(state, name, data) {
  if (name === 'started') {
    return {
      ...state,
      started: true,
      title: data.video_title || '',
      totalOnVideo: data.total_comments_video || 0,
      target: data.target || state.target,
    }
  }
  if (name === 'fetched' || name === 'classified') {
    return {
      ...state,
      started: true,
      fetched: data.fetched ?? state.fetched,
      classified: data.classified ?? state.classified,
      skipped: data.skipped ?? state.skipped,
      target: data.target || state.target,
      totalOnVideo: data.total_on_video || state.totalOnVideo,
    }
  }
  return state
}

export const initialProgress = (target) => ({
  started: false,
  title: '',
  target,
  totalOnVideo: 0,
  fetched: 0,
  classified: 0,
  skipped: 0,
})

/**
 * What the loading screen shows. `expected` is the most comments we can get:
 * the requested number, or fewer if the video has fewer (its count includes
 * replies, and YouTube may stop early for top comments, so it is approximate).
 */
export function progressView(p) {
  const expected = p.totalOnVideo > 0 ? Math.min(p.target, p.totalOnVideo) : p.target
  const processed = p.classified + p.skipped
  const share = expected > 0 ? Math.min(1, processed / expected) : 0
  const percent = p.started ? Math.min(99, Math.round(5 + 94 * share)) : 2
  const fetchDone = p.fetched > 0 && p.fetched >= expected
  const steps = [
    { label: 'Reading video details', status: p.started ? 'done' : 'active' },
    {
      label: 'Fetching comments',
      detail: p.started ? `${fmt(p.fetched)} of ~${fmt(expected)}` : '',
      status: fetchDone ? 'done' : p.started ? 'active' : 'pending',
    },
    {
      label: 'Classifying comments',
      detail:
        p.classified || p.skipped
          ? `${fmt(p.classified)} done` + (p.skipped ? ` · ${fmt(p.skipped)} skipped` : '')
          : '',
      status: p.classified + p.skipped === 0 ? 'pending' : fetchDone && share >= 1 ? 'done' : 'active',
    },
  ]
  return { percent, expected, steps }
}

const fmt = (n) => Number(n || 0).toLocaleString('en-US')
