// Run with: npm test  (uses Node's built-in test runner, no extra packages)
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { extractVideoId, checkUrl } from './youtube.mjs'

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
