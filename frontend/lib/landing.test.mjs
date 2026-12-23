import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { GOLD_TEST_SIZE, LIMITATIONS, SCORES, SCORE_NOTE, STEPS, scoreWidth, stepsFor } from './landing.mjs'

const README = readFileSync(new URL('../../README.md', import.meta.url), 'utf8')

test('scores match the README gold-test table', () => {
  const row = (start) => README.split('\n').find((l) => l.startsWith(start)) || ''
  assert.match(row('| **MuRIL v4 (default)**'), /\*\*0\.769\*\*/)
  assert.match(row('| MiniLM'), /\| 0\.706 /)
  assert.match(row('| Old app: ML ensemble'), /\| 0\.585 /)
  assert.deepEqual(
    SCORES.map((s) => s.score),
    [0.585, 0.706, 0.769],
  )
  assert.match(README, new RegExp(`${GOLD_TEST_SIZE} Latin-script YouTube comments`))
})

test('score text says macro-F1, never "% accurate"', () => {
  assert.match(SCORE_NOTE, /macro-F1 \(0 to 1, higher is better\)/)
  assert.doesNotMatch(SCORE_NOTE + LIMITATIONS.join(' '), /accura/i)
})

test('only MuRIL v4 is the dark main bar', () => {
  assert.deepEqual(
    SCORES.filter((s) => s.main).map((s) => s.name),
    ['MuRIL v4'],
  )
})

test('test-set note matches the README: automated passes, disagreements and spot-check by hand', () => {
  assert.match(
    SCORE_NOTE,
    /labeled in two automated passes\. A person settled every disagreement by hand and spot-checked a sample of the rest\./,
  )
  assert.match(
    README,
    /labeled in two automated passes\. I settled every disagreement by hand and spot-checked a sample of the rest\./,
  )
})

test('bars use a 0 to 1 scale', () => {
  assert.equal(scoreWidth(0.769), '76.9%')
  assert.equal(scoreWidth(0), '0%')
  assert.equal(scoreWidth(1.4), '100%')
})

test('the collect step names the server maximum', () => {
  assert.match(stepsFor(5000)[1].text, /up to 5,000 of the latest/)
  assert.match(stepsFor()[1].text, /up to 20,000 of the latest/)
  assert.deepEqual(STEPS, stepsFor(20000))
})
