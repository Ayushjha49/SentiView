/* Facts shown on the landing page ("How it works"). Scores are gold-test
   primary macro-F1 from README.md: 437 comments no model was trained or tuned
   on, labeled in two automated passes; a person settled every disagreement by
   hand and spot-checked a sample of the rest (docs/DATA_CARD.md). The test checks they still match the README. */

export const REPO_URL = 'https://github.com/Ayushjha49/SentiView'
export const README_URL = `${REPO_URL}#readme`

/* The three steps. maxLatest is the server's comment maximum (/api/health
   max_comments; 20,000 on a local server). */
export const stepsFor = (maxLatest = 20000) => [
  { title: 'Paste a link', text: 'Any YouTube video, Short or live stream with public comments.' },
  {
    title: 'SentiView collects the comments',
    text: `The top comments, or up to ${maxLatest.toLocaleString('en-US')} of the latest ones, straight from YouTube.`,
  },
  {
    title: 'The model labels each one',
    text: 'Positive, negative or neutral. You see the overall mood and every comment with its label.',
  },
]
export const STEPS = stepsFor()

export const SCORES = [
  { name: 'Original version', score: 0.585 },
  { name: 'MiniLM', score: 0.706 },
  { name: 'MuRIL v4', score: 0.769, main: true }, // the served model: the dark bar
]
export const GOLD_TEST_SIZE = 437

export const SCORE_NOTE =
  'Scores are macro-F1 (0 to 1, higher is better), which counts positive, negative and neutral ' +
  `equally. Tested on ${GOLD_TEST_SIZE} comments the models never trained on. They were labeled in ` +
  'two automated passes. A person settled every disagreement by hand and spot-checked a sample of the rest.'

export const LIMITATIONS = [
  'Jokes, sarcasm and slang can be labeled wrong.',
  'Comments written only in Devanagari or other non-Latin scripts are skipped.',
  'Results describe the comments analyzed, not every viewer.',
]

/* Bar width on a 0 to 1 scale, as a CSS percentage. */
export const scoreWidth = (score) => `${Math.round(Math.min(1, Math.max(0, score)) * 1000) / 10}%`
