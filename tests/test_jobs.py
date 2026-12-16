"""Stage 5: analysis jobs with Server-Sent Events progress, cancel, and paginated per-comment results."""

import json
import queue
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as A
import predictor as P
from jobs import Job, JobsBusy, JobStore
from src import youtube_fetcher as YF
from src.lang_markers import guess_language

URL = 'https://youtu.be/dQw4w9WgXcQ'


class FakeTransformer:
    """Stands in for the ONNX model: keyword rules, so labels vary."""

    name = 'fake'

    def proba(self, texts):
        out = []
        for t in texts:
            t = t.lower()
            if any(w in t for w in ('worst', 'bakwas', 'bekar', 'misleading')):
                out.append([0.8, 0.1, 0.1])
            elif any(w in t for w in ('okay', 'not bad')):
                out.append([0.2, 0.6, 0.2])
            else:
                out.append([0.1, 0.2, 0.7])
        return np.array(out)


def _fake_predictor():
    pred = P.SentimentPredictor()
    pred._onnx, pred._onnx_loaded = FakeTransformer(), True
    return pred


@pytest.fixture
def demo_client(monkeypatch):
    monkeypatch.setattr(A, 'get_predictor', _fake_predictor)
    monkeypatch.setattr(A, 'DEMO_MODE', True)
    monkeypatch.setattr(A, 'JOBS', JobStore(max_running=2))
    return TestClient(A.app, raise_server_exceptions=False)


def read_events(client, job_id, headers=None):
    events = []
    with client.stream('GET', f'/api/jobs/{job_id}/events', headers=headers or {}) as r:
        assert r.status_code == 200
        assert r.headers['content-type'].startswith('text/event-stream')
        ev = {}
        for line in r.iter_lines():
            if not line:
                if 'event' in ev:
                    events.append((int(ev['id']), ev['event'], json.loads(ev['data'])))
                ev = {}
            elif not line.startswith(':'):
                k, _, v = line.partition(': ')
                ev[k] = v
    return events


def _start(client, **body):
    r = client.post('/api/jobs', json={'url': URL, 'max_comments': 250, **body})
    assert r.status_code == 202, r.text
    return r.json()['job_id']


def test_job_streams_monotonic_progress_then_result(demo_client):
    job_id = _start(demo_client)
    events = read_events(demo_client, job_id)
    names = [n for _, n, _ in events]
    assert names[0] == 'started' and names[-1] == 'done'
    assert set(names[1:-1]) == {'fetched', 'classified'}
    assert [i for i, _, _ in events] == list(range(len(events)))
    fetched = [d['fetched'] for _, n, d in events if n == 'fetched']
    classified = [d['classified'] for _, n, d in events if n == 'classified']
    assert fetched == sorted(fetched) and fetched[-1] == 250
    assert classified == sorted(classified)
    assert events[0][2]['target'] == 250 and events[0][2]['is_demo'] is True
    done = events[-1][2]
    assert done['job_id'] == job_id and done['analyzed_count'] == classified[-1]
    assert done['model_used'] == 'transformer:fake'


def test_reconnect_with_last_event_id_replays_only_later_events(demo_client):
    job_id = _start(demo_client)
    all_events = read_events(demo_client, job_id)
    later = read_events(demo_client, job_id, headers={'Last-Event-ID': '2'})
    assert later == all_events[3:]


def test_comments_are_paginated_and_filterable(demo_client):
    job_id = _start(demo_client)
    read_events(demo_client, job_id)
    r = demo_client.get(f'/api/jobs/{job_id}/comments', params={'page': 2, 'page_size': 100})
    body = r.json()
    assert r.status_code == 200
    assert (body['total'], body['page'], body['pages'], len(body['items'])) == (250, 2, 3, 100)
    item = body['items'][0]
    assert item['index'] == 100
    assert set(item) == {
        'index',
        'text',
        'likes',
        'published',
        'label',
        'confidence',
        'scores',
        'language_approx',
    }
    assert abs(sum(item['scores'].values()) - 1) < 1e-3

    neg = demo_client.get(
        f'/api/jobs/{job_id}/comments', params={'label': 'negative', 'page_size': 200}
    ).json()
    assert neg['total'] > 0 and {i['label'] for i in neg['items']} == {'negative'}

    by_likes = demo_client.get(f'/api/jobs/{job_id}/comments', params={'sort': 'likes'}).json()['items']
    likes = [i['likes'] for i in by_likes]
    assert likes == sorted(likes, reverse=True)

    en = demo_client.get(
        f'/api/jobs/{job_id}/comments', params={'language_approx': 'en', 'page_size': 200}
    ).json()
    assert {i['language_approx'] for i in en['items']} == {'en'}


def test_comment_page_size_is_capped(demo_client):
    job_id = _start(demo_client)
    read_events(demo_client, job_id)
    assert demo_client.get(f'/api/jobs/{job_id}/comments', params={'page_size': 5000}).status_code == 422
    assert demo_client.get(f'/api/jobs/{job_id}/comments', params={'label': 'happy'}).status_code == 422


def test_sync_analyze_also_exposes_comments(demo_client):
    r = demo_client.post('/api/analyze', json={'url': URL, 'max_comments': 30})
    job_id = r.json()['job_id']
    page = demo_client.get(f'/api/jobs/{job_id}/comments').json()
    assert page['total'] == r.json()['analyzed_count']


def test_job_status_endpoint(demo_client):
    job_id = _start(demo_client)
    read_events(demo_client, job_id)
    s = demo_client.get(f'/api/jobs/{job_id}').json()
    assert s['state'] == 'done' and s['result']['job_id'] == job_id and s['progress']['fetched'] == 250


def test_unknown_job_is_404(demo_client):
    for path in ('/api/jobs/nope/events', '/api/jobs/nope', '/api/jobs/nope/comments'):
        assert demo_client.get(path).status_code == 404


def test_bad_url_and_missing_key_fail_fast(demo_client, monkeypatch):
    assert demo_client.post('/api/jobs', json={'url': 'not a url'}).status_code == 400
    monkeypatch.setattr(A, 'DEMO_MODE', False)
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', '')
    assert demo_client.post('/api/jobs', json={'url': URL}).status_code == 503


class SlowFetch:
    """A fetch job that sends one page, then waits until stopped."""

    def __init__(self):
        self.pages, self.metadata = queue.Queue(), {'title': 't', 'comment_count': 5000}
        self.status = {'stop_reason': None, 'fetched': 0}
        self.stopped = threading.Event()
        self.pages.put([{'text': f'great video {i}', 'likes': i} for i in range(100)])

    def stop(self):
        self.stopped.set()


def test_cancel_stops_the_job_and_the_fetch(demo_client, monkeypatch):
    fetch = SlowFetch()
    monkeypatch.setattr(A, 'DEMO_MODE', False)
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', 'FAKEKEY123')
    monkeypatch.setattr(YF, 'fetch_comments_pipelined', lambda **k: fetch)
    job_id = _start(demo_client, max_comments=1000)
    for _ in range(100):  # wait until the first page is classified
        p = demo_client.get(f'/api/jobs/{job_id}').json()['progress']
        if p and p['classified'] == 100:
            break
        time.sleep(0.05)
    assert demo_client.delete(f'/api/jobs/{job_id}').status_code == 202
    events = read_events(demo_client, job_id)
    assert events[-1][1] == 'cancelled'
    assert fetch.stopped.wait(2)
    assert demo_client.get(f'/api/jobs/{job_id}/comments').status_code == 409


def test_youtube_error_becomes_failed_event(demo_client, monkeypatch):
    def fail(**k):
        raise YF.YouTubeAPIError('Comments are disabled for this video.', 403)

    monkeypatch.setattr(A, 'DEMO_MODE', False)
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', 'FAKEKEY123')
    monkeypatch.setattr(YF, 'fetch_comments_pipelined', fail)
    events = read_events(demo_client, _start(demo_client))
    assert events == [(0, 'failed', {'status': 403, 'error': 'Comments are disabled for this video.'})]


def test_unexpected_error_hides_details(demo_client, monkeypatch):
    def boom(**k):
        raise KeyError('/secret/path key=FAKEKEY123')

    monkeypatch.setattr(A, 'DEMO_MODE', False)
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', 'FAKEKEY123')
    monkeypatch.setattr(YF, 'fetch_comments_pipelined', boom)
    (_, name, data), *_ = read_events(demo_client, _start(demo_client))
    assert name == 'failed' and data['status'] == 500
    assert 'secret' not in data['error'] and 'FAKEKEY' not in data['error']


# ── Job store ───────────────────────────────────────────────────────────────
def test_store_returns_busy_when_all_slots_are_taken():
    store, release = JobStore(max_running=1), threading.Event()

    def work(job):
        release.wait(5)
        job.finish({}, [])

    store.submit(work)
    with pytest.raises(JobsBusy):
        store.submit(work)
    release.set()
    time.sleep(0.2)
    store.submit(lambda job: job.finish({}, []))  # a slot is free again


def test_busy_maps_to_429(demo_client, monkeypatch):
    class Full(JobStore):
        def submit(self, work):
            raise JobsBusy()

    monkeypatch.setattr(A, 'JOBS', Full())
    assert demo_client.post('/api/jobs', json={'url': URL}).status_code == 429


def test_store_drops_old_and_excess_finished_jobs(monkeypatch):
    store = JobStore(max_running=1, ttl_s=60, max_stored=2)
    jobs = [store.add_finished({}, []) for _ in range(3)]
    assert store.get(jobs[0].id) is None and store.get(jobs[2].id) is not None
    jobs[2].finished_at -= 120
    assert store.get(jobs[2].id) is None


def test_no_events_after_a_terminal_event():
    job = Job('x')
    job.fail(500, 'boom')
    job.emit('classified', {})
    assert [n for _, n, _ in job.events] == ['failed'] and job.state == 'failed'


def test_work_that_forgets_to_finish_ends_as_error():
    store = JobStore(max_running=1)
    job = store.submit(lambda job: None)
    for _ in range(50):
        if job.finished:
            break
        time.sleep(0.02)
    assert job.state == 'failed'


# ── Language tag heuristic ──────────────────────────────────────────────────
@pytest.mark.parametrize(
    'text, tag',
    [
        ('This is the best song ever', 'en'),
        ('ekdam ramro geet xa dai', 'ne_rom'),
        ('this song is so good, ramro xa', 'ne_en_mix'),
        ('bahut accha laga bhai', 'hi_rom'),
        ('यो गीत राम्रो छ', 'other'),
        ('🔥🔥🔥', 'unknown'),
    ],
)
def test_guess_language(text, tag):
    assert guess_language(text) == tag
