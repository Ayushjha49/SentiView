/* Results-page logic without React: summary sentence, counts, the per-comment URL,
   and helpers for the comment list. Numbers use en-US grouping (397,595). */

export const LABELS = ['positive', 'negative', 'neutral']
export const LABEL_NAMES = { positive: 'Positive', negative: 'Negative', neutral: 'Neutral' }

export const formatCount = (n) => Number(n || 0).toLocaleString('en-US')
const pct = (x) => `${Number(x || 0).toFixed(1)}%`

// Same thresholds and tie-break as backend predictor.summarize_predictions.
const CLEAR_MARGIN_PP = 10
const LEAN_MARGIN_PP = 5
const TIE_PRIORITY = { neutral: 0, positive: 1, negative: 2 }

/* Labels ranked by share (largest first), ties broken like the backend. */
export function rankLabels(distribution = {}) {
  return ['negative', 'neutral', 'positive']
    .map((key) => ({ key, share: Number(distribution[key] || 0) }))
    .sort((a, b) => b.share - a.share || TIE_PRIORITY[a.key] - TIE_PRIORITY[b.key])
}

function strengthOf(result, top, second) {
  if (['clear', 'lean', 'split'].includes(result.verdict_strength)) return result.verdict_strength
  const margin = top.share - second.share
  return margin >= CLEAR_MARGIN_PP ? 'clear' : margin >= LEAN_MARGIN_PP ? 'lean' : 'split'
}

/* What the verdict box shows. A split verdict names no winner: "Mixed".
   Clear and lean verdicts keep the top label. */
export const STRENGTH_TEXT = { clear: 'Clear lead', lean: 'Slight lead', split: 'Too close to call' }

export function verdictDisplay(result = {}) {
  let strength = result.verdict_strength
  if (!['clear', 'lean', 'split'].includes(strength)) {
    const [top, second] = rankLabels(result.distribution)
    strength = result.distribution ? strengthOf(result, top, second) : undefined
  }
  const strengthText = STRENGTH_TEXT[strength] || ''
  if (strength === 'split') return { kind: 'mixed', label: 'Mixed', strengthText }
  const kind = LABELS.includes(result.overall_sentiment) ? result.overall_sentiment : 'neutral'
  return { kind, label: LABEL_NAMES[kind], strengthText }
}

/* One plain sentence under the verdict, built only from the result.
   "Most" is used only when the top share is above 50 %. */
export function summarySentence(result) {
  const dist = result?.distribution
  if (!dist) return ''
  const [top, second] = rankLabels(dist)
  if (!top || top.share <= 0) return ''
  const strength = strengthOf(result, top, second)
  const t = `${top.key} (${pct(top.share)})`
  const s = `${second.key} (${pct(second.share)})`

  if (strength === 'split') {
    return `No clear verdict: ${t} and ${s} comments are too close to call.`
  }
  if (top.share > 50) {
    return strength === 'lean'
      ? `Most of the analyzed comments are ${t}, with ${s} close behind.`
      : `Most of the analyzed comments are ${t}.`
  }
  return strength === 'lean'
    ? `Slightly more of the analyzed comments are ${t} than ${s}.`
    : `The largest group of analyzed comments is ${t}, ahead of ${s}.`
}

/* "Based on 936 of 397,595 comments" (the video's total only when it is known and larger). */
export function basedOnText(analyzed, totalOnVideo) {
  const a = Number(analyzed || 0)
  const t = Number(totalOnVideo || 0)
  const noun = a === 1 ? 'comment' : 'comments'
  return t > a
    ? `Based on ${formatCount(a)} of ${formatCount(t)} comments`
    : `Based on ${formatCount(a)} ${noun}`
}

/* Why comments were skipped, in plain words: ["27 in other scripts", "3 spam"]. */
export function skippedParts(skipped = {}) {
  const n = (k) => Number(skipped[k] || 0)
  const scripts = n('devanagari') + n('other_script')
  const parts = []
  if (scripts)
    parts.push(`${formatCount(scripts)} in other scripts${n('devanagari') ? ' (such as Devanagari)' : ''}`)
  if (n('empty_from_api')) parts.push(`${formatCount(n('empty_from_api'))} with no text (stickers or GIFs)`)
  if (n('no_usable_text'))
    parts.push(
      `${formatCount(n('no_usable_text'))} with no readable words (only numbers, symbols or very short text)`,
    )
  if (n('spam')) parts.push(`${formatCount(n('spam'))} spam`)
  return parts
}

export const skippedTotal = (skipped = {}) => Object.values(skipped).reduce((a, b) => a + Number(b || 0), 0)

/* ── Comment list ─────────────────────────────────── */
export const COMMENT_FILTERS = [
  { id: 'all', name: 'All' },
  { id: 'positive', name: 'Positive' },
  { id: 'negative', name: 'Negative' },
  { id: 'neutral', name: 'Neutral' },
]
export const COMMENT_SORTS = [
  { id: 'likes', name: 'Most liked' },
  { id: 'original', name: 'YouTube order' },
]
export const DEFAULT_SORT = 'likes'
export const COMMENTS_PAGE_SIZE = 10

/* Text of a filter button: the count is shown on the selected filter only, from the API's total. */
export function filterButtonLabel(name, total, selected) {
  return selected && Number.isFinite(total) ? `${name} (${formatCount(total)})` : name
}

/* GET /api/jobs/{job_id}/comments with page, page_size, label (omitted for "all") and sort. */
export function commentsUrl(
  apiBase,
  jobId,
  { page = 1, pageSize = COMMENTS_PAGE_SIZE, label = 'all', sort = DEFAULT_SORT } = {},
) {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize), sort })
  if (label && label !== 'all') params.set('label', label)
  return `${apiBase}/api/jobs/${encodeURIComponent(jobId)}/comments?${params}`
}

export const EXPIRED_MESSAGE =
  'These results are no longer on the server. Run the analysis again to see comments.'
export const ERROR_MESSAGE = 'The comments could not be loaded. Try again in a moment.'

/* Which state a failed comments request puts the list in. The server keeps a job about
   30 minutes; after that it answers 404 "Unknown or expired job". */
export function commentsErrorState(status) {
  return status === 404
    ? { kind: 'expired', message: EXPIRED_MESSAGE }
    : { kind: 'error', message: ERROR_MESSAGE }
}

export const likesText = (n) => `${formatCount(n)} ${Number(n) === 1 ? 'like' : 'likes'}`

/* "Showing 10 of 557" under the list. */
export const shownText = (shown, total) => `Showing ${formatCount(shown)} of ${formatCount(total)}`

/* Only the newest request may update the list: call next() before a request and keep
   the token; when the answer arrives, use it only if isCurrent(token). */
export function latestOnly() {
  let current = 0
  return {
    next: () => ++current,
    isCurrent: (token) => token === current,
  }
}

/* Average confidence, in plain words (it is not accuracy). */
export const confidenceText = (mean) => `${Math.round(Number(mean || 0) * 100)}%`
