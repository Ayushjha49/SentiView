import { test } from 'node:test'
import assert from 'node:assert/strict'
import { followJob, initialProgress, progressView, reduceProgress } from './jobs.mjs'

class FakeEventSource {
  constructor(url) {
    this.url = url
    this.readyState = 1
    this.handlers = {}
    FakeEventSource.last = this
  }
  addEventListener(name, fn) {
    ;(this.handlers[name] ||= []).push(fn)
  }
  close() {
    this.readyState = 2
  }
  fire(name, data) {
    for (const fn of this.handlers[name] || [])
      fn({ data: data === undefined ? undefined : JSON.stringify(data) })
  }
}

test('progress events reach onEvent and done resolves with the result', async () => {
  const seen = []
  const { promise } = followJob('/api/jobs/x/events', (n, d) => seen.push([n, d.fetched]), FakeEventSource)
  const es = FakeEventSource.last
  es.fire('started', { target: 100 })
  es.fire('fetched', { fetched: 100 })
  es.fire('done', { success: true, job_id: 'x' })
  assert.deepEqual(await promise, { success: true, job_id: 'x' })
  assert.deepEqual(seen, [
    ['started', undefined],
    ['fetched', 100],
  ])
  assert.equal(es.readyState, 2)
})

test('failed rejects with the server message and status', async () => {
  const { promise } = followJob('/e', () => {}, FakeEventSource)
  FakeEventSource.last.fire('failed', { status: 403, error: 'Comments are disabled for this video.' })
  await assert.rejects(promise, (e) => e.message.includes('disabled') && e.status === 403)
})

test('cancelled rejects with cancelled=true', async () => {
  const { promise } = followJob('/e', () => {}, FakeEventSource)
  FakeEventSource.last.fire('cancelled', {})
  await assert.rejects(promise, (e) => e.cancelled === true)
})

test('a dropped connection only rejects once the browser gives up', async () => {
  const { promise } = followJob('/e', () => {}, FakeEventSource)
  const es = FakeEventSource.last
  let settled = false
  promise.catch(() => {}).finally(() => (settled = true))
  es.fire('error') // reconnecting
  await new Promise((r) => setTimeout(r, 0))
  assert.equal(settled, false)
  es.readyState = 2
  es.fire('error')
  await assert.rejects(promise, /Lost the connection/)
})

test('cut connections mid-run: the stream reconnects and still finishes with the result', async () => {
  // A proxy ending requests after ~4 minutes: the browser fires 'error' while it reconnects
  // (readyState 0), then the server replays only the events after Last-Event-ID.
  let p = initialProgress(5000)
  const { promise } = followJob('/e', (n, d) => (p = reduceProgress(p, n, d)), FakeEventSource)
  const es = FakeEventSource.last
  es.fire('started', { target: 5000, total_comments_video: 9000 })
  for (let page = 1; page <= 50; page++) {
    es.fire('classified', { fetched: page * 100, classified: page * 98, skipped: page * 2, target: 5000 })
    if (page % 10 === 0) {
      es.readyState = 0
      es.fire('error')
      es.readyState = 1
    }
  }
  es.fire('done', { success: true, analyzed_count: 4900 })
  assert.deepEqual(await promise, { success: true, analyzed_count: 4900 })
  assert.equal(p.classified, 4900)
  assert.equal(p.skipped, 100)
})

test('progress view: percent grows and steps advance', () => {
  let p = initialProgress(500)
  assert.equal(progressView(p).percent, 2)
  assert.equal(progressView(p).steps[0].status, 'active')

  p = reduceProgress(p, 'started', { target: 500, total_comments_video: 300, video_title: 'T' })
  let v = progressView(p)
  assert.equal(v.expected, 300) // the video has fewer than requested
  assert.deepEqual(
    v.steps.map((s) => s.status),
    ['done', 'active', 'pending'],
  )

  p = reduceProgress(p, 'classified', { fetched: 200, classified: 190, skipped: 10, target: 500 })
  v = progressView(p)
  assert.equal(v.percent, Math.round(5 + 94 * (200 / 300)))
  assert.equal(v.steps[2].detail, '190 done · 10 skipped')

  p = reduceProgress(p, 'classified', { fetched: 300, classified: 290, skipped: 10 })
  v = progressView(p)
  assert.equal(v.percent, 99) // 100 only when the result arrives
  assert.deepEqual(
    v.steps.map((s) => s.status),
    ['done', 'done', 'done'],
  )
})
