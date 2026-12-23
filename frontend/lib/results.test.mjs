import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  basedOnText,
  commentsErrorState,
  commentsUrl,
  filterButtonLabel,
  latestOnly,
  likesText,
  rankLabels,
  shownText,
  skippedParts,
  skippedTotal,
  summarySentence,
  verdictDisplay,
} from './results.mjs'

const result = (positive, neutral, negative, verdict_strength) => ({
  distribution: { positive, neutral, negative },
  verdict_strength,
})

test('summary: clear majority above 50 % says "Most"', () => {
  assert.equal(
    summarySentence(result(59.5, 25.0, 15.5, 'clear')),
    'Most of the analyzed comments are positive (59.5%).',
  )
})

test('summary: lean above 50 % names the runner-up', () => {
  assert.equal(
    summarySentence(result(53.0, 45.0, 2.0, 'lean')),
    'Most of the analyzed comments are positive (53.0%), with neutral (45.0%) close behind.',
  )
})

test('summary: never "Most" at or below 50 %', () => {
  const clear = summarySentence(result(45.0, 30.0, 25.0, 'clear'))
  assert.equal(clear, 'The largest group of analyzed comments is positive (45.0%), ahead of neutral (30.0%).')
  const lean = summarySentence(result(41.0, 35.0, 24.0, 'lean'))
  assert.equal(lean, 'Slightly more of the analyzed comments are positive (41.0%) than neutral (35.0%).')
  const half = summarySentence(result(50.0, 38.0, 12.0, 'clear'))
  assert.ok(!half.startsWith('Most'), half)
})

test('summary: split says too close to call, even above 50 %', () => {
  assert.equal(
    summarySentence(result(40.1, 38.0, 21.9, 'split')),
    'No clear verdict: positive (40.1%) and neutral (38.0%) comments are too close to call.',
  )
  assert.ok(!summarySentence(result(51.0, 47.0, 2.0, 'split')).includes('Most'))
})

test('summary: negative and neutral verdicts, and strength computed when missing', () => {
  assert.equal(
    summarySentence(result(10.0, 20.0, 70.0)),
    'Most of the analyzed comments are negative (70.0%).',
  )
  assert.equal(summarySentence(result(20.0, 44.0, 36.0)).startsWith('Slightly more'), true)
  assert.equal(summarySentence({}), '')
})

test('ranking breaks exact ties like the backend (neutral first)', () => {
  assert.deepEqual(
    rankLabels({ positive: 40, neutral: 40, negative: 20 }).map((r) => r.key),
    ['neutral', 'positive', 'negative'],
  )
})

test('"Based on" line', () => {
  assert.equal(basedOnText(936, 397595), 'Based on 936 of 397,595 comments')
  assert.equal(basedOnText(936, 0), 'Based on 936 comments')
  assert.equal(basedOnText(500, 480), 'Based on 500 comments') // count on the video can lag
  assert.equal(basedOnText(1, 0), 'Based on 1 comment')
})

test('skipped comments in plain words', () => {
  const s = { empty_from_api: 4, spam: 1, devanagari: 20, other_script: 7, no_usable_text: 0 }
  assert.deepEqual(skippedParts(s), [
    '27 in other scripts (such as Devanagari)',
    '4 with no text (stickers or GIFs)',
    '1 spam',
  ])
  assert.deepEqual(skippedParts({ other_script: 3 }), ['3 in other scripts'])
  assert.deepEqual(skippedParts({ no_usable_text: 5 }), [
    '5 with no readable words (only numbers, symbols or very short text)',
  ])
  assert.equal(skippedTotal(s), 32)
  assert.deepEqual(skippedParts({}), [])
})

test('count is shown on the selected filter only, from the API total', () => {
  assert.equal(filterButtonLabel('Positive', 1557, true), 'Positive (1,557)')
  assert.equal(filterButtonLabel('Positive', 1557, false), 'Positive')
  assert.equal(filterButtonLabel('All', undefined, true), 'All') // before the first answer
  assert.equal(filterButtonLabel('Neutral', 0, true), 'Neutral (0)')
})

test('comments URL', () => {
  assert.equal(
    commentsUrl('http://localhost:8000', 'abc123'),
    'http://localhost:8000/api/jobs/abc123/comments?page=1&page_size=10&sort=likes',
  )
  assert.equal(
    commentsUrl('', 'abc123', { page: 3, label: 'negative', sort: 'original' }),
    '/api/jobs/abc123/comments?page=3&page_size=10&sort=original&label=negative',
  )
  assert.ok(commentsUrl('', 'a/b?c').includes('/api/jobs/a%2Fb%3Fc/comments?'))
})

test('expired results (404) and other errors', () => {
  assert.equal(commentsErrorState(404).kind, 'expired')
  assert.match(commentsErrorState(404).message, /Run the analysis again to see comments/)
  assert.equal(commentsErrorState(500).kind, 'error')
  assert.equal(commentsErrorState(0).kind, 'error') // network failure
})

test('only the newest request may update the list', () => {
  const gate = latestOnly()
  const slow = gate.next() // e.g. filter "Positive"
  const fast = gate.next() // user switched to "Negative"
  assert.equal(gate.isCurrent(slow), false)
  assert.equal(gate.isCurrent(fast), true)
})

test('small texts', () => {
  assert.equal(likesText(1), '1 like')
  assert.equal(likesText(12345), '12,345 likes')
  assert.equal(shownText(10, 557), 'Showing 10 of 557')
})

test('verdictDisplay: split shows Mixed, clear and lean keep the winner', () => {
  const split = verdictDisplay({ ...result(40, 38, 22, 'split'), overall_sentiment: 'positive' })
  assert.deepEqual(split, { kind: 'mixed', label: 'Mixed', strengthText: 'Too close to call' })
  const lean = verdictDisplay({ ...result(53, 45, 2, 'lean'), overall_sentiment: 'positive' })
  assert.deepEqual(lean, { kind: 'positive', label: 'Positive', strengthText: 'Slight lead' })
  const clear = verdictDisplay({ ...result(10, 20, 70, 'clear'), overall_sentiment: 'negative' })
  assert.deepEqual(clear, { kind: 'negative', label: 'Negative', strengthText: 'Clear lead' })
  // No verdict_strength from the server: worked out from the margin.
  const noStrength = verdictDisplay({ ...result(41, 39, 20), overall_sentiment: 'positive' })
  assert.equal(noStrength.label, 'Mixed')
})
