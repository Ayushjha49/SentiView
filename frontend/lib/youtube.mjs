/*
 * As-you-type YouTube URL check. Mirrors extract_video_id() in
 * backend/src/youtube_fetcher.py (audit BE-12); both are tested against
 * tests/fixtures/url_cases.json. The backend still checks again on submit.
 */

const VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/
const PATH_ID_PREFIXES = ['shorts', 'live', 'embed', 'v', 'e']
const YT_HOSTS = ['youtube.com', 'youtube-nocookie.com']

const validId = (vid) => (vid && VIDEO_ID_RE.test(vid) ? vid : null)

/** Returns the 11-character video ID, or null if this is not a YouTube video link. */
export function extractVideoId(input) {
  let url = (input || '').trim()
  if (VIDEO_ID_RE.test(url)) return url
  if (!url.includes('://')) url = 'https://' + url

  let parsed
  try {
    parsed = new URL(url)
  } catch {
    return null
  }
  const host = parsed.hostname.toLowerCase()
  const parts = parsed.pathname.split('/').filter(Boolean)

  if (host === 'youtu.be' || host === 'www.youtu.be') return parts.length ? validId(parts[0]) : null

  if (YT_HOSTS.some((h) => host === h || host.endsWith('.' + h))) {
    if (parts[0] === 'watch') return validId(parsed.searchParams.get('v'))
    if (parts.length >= 2 && PATH_ID_PREFIXES.includes(parts[0])) return validId(parts[1])
  }
  return null
}

/** Plain-language status for the URL field: { state: 'empty' | 'valid' | 'invalid', videoId, message }. */
export function checkUrl(input) {
  if (!(input || '').trim()) return { state: 'empty', videoId: null, message: '' }
  const videoId = extractVideoId(input)
  if (videoId) return { state: 'valid', videoId, message: 'Looks good — this is a YouTube video link.' }
  return {
    state: 'invalid',
    videoId: null,
    message:
      'This doesn’t look like a YouTube video link. Paste a link like youtube.com/watch?v=… or youtu.be/…',
  }
}

export const EMPTY_LINK_MESSAGE = 'Paste a YouTube link first.'

/** Why Analyze cannot start yet (null when the link is fine). Analyze always looks
 *  active; clicking it with an empty or wrong link shows this message instead. */
export function submitProblem(input) {
  const check = checkUrl(input)
  if (check.state === 'valid') return null
  if (check.state === 'empty') return EMPTY_LINK_MESSAGE
  return check.message // a wrong link: only the specific reason
}
