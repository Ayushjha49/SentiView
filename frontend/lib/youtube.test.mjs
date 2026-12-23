// Run with: npm test  (uses Node's built-in test runner, no extra packages)
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { extractVideoId, checkUrl, submitProblem } from './youtube.mjs'

const cases = JSON.parse(
  readFileSync(new URL('../../tests/fixtures/url_cases.json', import.meta.url), 'utf8'),
)

test('accepts the same video links as the backend', () => {
  for (const [url, id] of cases.valid) assert.equal(extractVideoId(url), id, url)
})

test('rejects the same inputs as the backend', () => {
  for (const url of cases.invalid) assert.equal(extractVideoId(url), null, url)
})

test('checkUrl gives a plain-language state', () => {
  assert.equal(checkUrl('').state, 'empty')
  assert.equal(checkUrl('https://youtu.be/dQw4w9WgXcQ').state, 'valid')
  assert.equal(checkUrl('hello').state, 'invalid')
})

test('submitProblem: empty or wrong links get a clear message, valid ones none', () => {
  assert.equal(submitProblem(''), 'Paste a YouTube link first.')
  assert.equal(submitProblem('   '), 'Paste a YouTube link first.')
  // A wrong link: only the specific reason, without "Paste a YouTube link first."
  assert.equal(submitProblem('hello'), checkUrl('hello').message)
  assert.match(submitProblem('hello'), /^This doesn’t look like a YouTube video link/)
  assert.doesNotMatch(submitProblem('hello'), /Paste a YouTube link first/)
  assert.equal(submitProblem('https://youtu.be/dQw4w9WgXcQ'), null)
})
