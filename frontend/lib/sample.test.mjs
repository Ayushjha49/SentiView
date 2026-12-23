import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  DEFAULT_COUNT,
  SAMPLE_LIMITS,
  clampCount,
  countForType,
  estimateSeconds,
  estimateText,
  formatDuration,
  sampleLimits,
  serverMax,
} from './sample.mjs'

test('slider limits: Latest 100 to 20,000, Top 100 to 1,200, default 1,000', () => {
  assert.deepEqual([SAMPLE_LIMITS.time.min, SAMPLE_LIMITS.time.max], [100, 20000])
  assert.deepEqual([SAMPLE_LIMITS.relevance.min, SAMPLE_LIMITS.relevance.max], [100, 1200])
  assert.equal(DEFAULT_COUNT, 1000)
})

test('typed numbers are corrected to whole hundreds inside the limits', () => {
  assert.equal(clampCount('20000', 'time'), 20000)
  assert.equal(clampCount('25000', 'time'), 20000)
  assert.equal(clampCount('20,000', 'time'), 20000)
  assert.equal(clampCount('1234', 'time'), 1200)
  assert.equal(clampCount('50', 'time'), 100)
  assert.equal(clampCount('-5', 'time'), 100)
  assert.equal(clampCount('5000', 'relevance'), 1200)
  assert.equal(clampCount('', 'time'), 1000)
  assert.equal(clampCount('abc', 'relevance'), 1000)
  assert.equal(clampCount(700, 'relevance'), 700)
})

test('switching type keeps the number if allowed, otherwise the maximum', () => {
  assert.equal(countForType(1000, 'relevance'), 1000)
  assert.equal(countForType(5000, 'relevance'), 1200)
  assert.equal(countForType(1200, 'time'), 1200)
  assert.equal(countForType(20000, 'time'), 20000)
  // "Switch to Latest" keeps every number Top allows.
  for (let n = SAMPLE_LIMITS.relevance.min; n <= SAMPLE_LIMITS.relevance.max; n += 100) {
    assert.equal(countForType(n, 'time'), n)
  }
})

test('time estimates in plain words', () => {
  assert.equal(formatDuration(3), 'About 5 seconds')
  assert.equal(formatDuration(24), 'About 25 seconds')
  assert.equal(formatDuration(70), 'About 1 minute')
  assert.equal(formatDuration(480), 'About 8 minutes')
  // More comments never take less time; MiniLM is never slower than MuRIL.
  for (const model of ['muril', 'minilm']) {
    assert.ok(estimateSeconds(20000, model) > estimateSeconds(1000, model))
  }
  for (const n of [100, 1000, 5000, 20000]) {
    assert.ok(estimateSeconds(n, 'minilm') <= estimateSeconds(n, 'muril'))
  }
})

test('MiniLM hint only above 5,000 with MuRIL', () => {
  assert.equal(estimateText(5000, 'muril').hint, '')
  assert.equal(estimateText(5100, 'muril').hint, 'MiniLM is faster for large samples.')
  assert.equal(estimateText(20000, 'minilm').hint, '')
  assert.match(estimateText(1000, 'muril').time, /^About \d+ (seconds|minutes?)$/)
})

test('the maximum comes from /api/health: 5,000 online, 20,000 locally', () => {
  assert.equal(serverMax({ max_comments: 5000 }), 5000)
  assert.equal(serverMax({ max_comments: 20000 }), 20000)
  assert.equal(serverMax({ max_comments: 5050 }), 5000) // whole hundreds
  assert.equal(serverMax(null), 20000) // before health answers, or if it fails
  assert.equal(serverMax({}), 20000)
  assert.equal(serverMax({ max_comments: 'x' }), 20000)
  assert.equal(serverMax({ max_comments: 10 }), 20000)

  const online = sampleLimits(5000)
  assert.deepEqual(online, { relevance: { min: 100, max: 1200 }, time: { min: 100, max: 5000 } })
  assert.equal(clampCount('20000', 'time', online), 5000)
  assert.equal(clampCount('4,500', 'time', online), 4500)
  assert.equal(countForType(20000, 'time', online), 5000)
  assert.equal(countForType(1200, 'time', online), 1200)
  assert.equal(sampleLimits(500).relevance.max, 500) // Top never above the server maximum
})
