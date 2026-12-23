/* How many comments to analyze: limits per sample type, the slider/number-box
   rules, and a rough time estimate per model. No React here, so node can test it. */

export const STEP = 100
export const DEFAULT_COUNT = 1000

// Top comments: YouTube shares only about 1,200 per video. Latest: up to the
// server's maximum, which /api/health reports as max_comments (20,000 on a local
// server, lower online). Until health answers, the local maximum is assumed; the
// server clamps a larger request anyway.
export const TOP_MAX = 1200
export const LOCAL_MAX = 20000

/* The server's maximum from a /api/health answer, in whole hundreds; LOCAL_MAX
   if there is no answer (yet) or it has no usable number. */
export function serverMax(health) {
  const n = Number(health?.max_comments)
  if (!Number.isFinite(n) || n < STEP) return LOCAL_MAX
  return Math.floor(n / STEP) * STEP
}

/* Slider limits per sample type for a server maximum. */
export function sampleLimits(max = LOCAL_MAX) {
  return {
    relevance: { min: STEP, max: Math.min(TOP_MAX, max) },
    time: { min: STEP, max },
  }
}

export const SAMPLE_LIMITS = sampleLimits(LOCAL_MAX)

const limitsFor = (order, limits) => limits[order] || limits.relevance

/* A typed or slider value made valid for the sample type: whole hundreds,
   inside the limits. Anything that is not a number gives the default. */
export function clampCount(value, order, limits = SAMPLE_LIMITS) {
  const { min, max } = limitsFor(order, limits)
  const n = typeof value === 'number' ? value : Number(String(value ?? '').replace(/[\s,]/g, ''))
  if (!Number.isFinite(n) || String(value ?? '').trim() === '') return Math.min(DEFAULT_COUNT, max)
  return Math.min(max, Math.max(min, Math.round(n / STEP) * STEP))
}

/* Switching sample type keeps the number if the new type allows it, else its maximum.
   (Top -> Latest therefore always keeps the number: every Top count is allowed.) */
export function countForType(count, order, limits = SAMPLE_LIMITS) {
  const { min, max } = limitsFor(order, limits)
  if (count > max) return max
  if (count < min) return min
  return count
}

/* Measured on an M2 Mac with the server's 2 threads (2026-12-23), on
   20,000 latest comments of a popular music video: MuRIL labeled about 55
   comments a second (17,823 in 327 s in all), MiniLM about 190 (95 s in all);
   fetching took 0.2 to 0.36 s per page of 100 (43 s and 72 s), and 11 % of the
   comments were skipped. Fetching does not wait for the model, so a run takes
   about as long as the slower of the two, plus a few seconds to start. */
export const SPEED = {
  muril: { perSecond: 55 },
  minilm: { perSecond: 190 },
}
export const FETCH_S_PER_PAGE = 0.35
export const START_S = 3
const KEPT_SHARE = 0.89 // the rest is skipped (no text, other scripts, spam)

export function estimateSeconds(count, model) {
  const speed = SPEED[model] || SPEED.muril
  const fetchS = (count / STEP) * FETCH_S_PER_PAGE
  const labelS = (count * KEPT_SHARE) / speed.perSecond
  return START_S + Math.max(fetchS, labelS)
}

export function formatDuration(seconds) {
  if (seconds < 55) return `About ${Math.max(5, Math.round(seconds / 5) * 5)} seconds`
  const minutes = Math.round(seconds / 60)
  return minutes <= 1 ? 'About 1 minute' : `About ${minutes} minutes`
}

export const LARGE_SAMPLE = 5000
export const FASTER_HINT = 'MiniLM is faster for large samples.'

/* The estimate line under the slider, and the MiniLM hint for big MuRIL runs.
   It never changes the model. */
export function estimateText(count, model) {
  return {
    time: formatDuration(estimateSeconds(count, model)),
    hint: model !== 'minilm' && count > LARGE_SAMPLE ? FASTER_HINT : '',
  }
}
