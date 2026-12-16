/*
 * Example videos on the landing page. English and Nepali are the owner-approved
 * smoke-test videos (scripts/smoke_videos.json); Hindi is from the approved
 * gold-set video list (scripts/gold/videos_v1.json). Clicking one only fills in
 * the link; nothing is fetched until the user presses Analyze.
 */
const EXAMPLES = [
  { lang: 'English', label: 'Music video', id: 'dQw4w9WgXcQ' },
  { lang: 'Nepali', label: 'Comedy podcast', id: 'zj-KQgEnRB0' },
  { lang: 'Hindi', label: 'Tech review', id: '1QY0n95bi90' },
]

export default EXAMPLES
