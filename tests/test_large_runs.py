"""Runs of up to 20,000 latest comments: limits, page buffer, cancel, stored-comment cap."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from test_fetcher import VID, FakeSession, _drain, patch_api  # noqa: F401  (fixture)
from test_predictor import _stub_predictor

import schemas
from jobs import JobStore
from predictor import AnalysisCancelled
from src import youtube_fetcher as YF

BACKEND = Path(__file__).resolve().parents[1] / 'backend'


# ── Limits ──────────────────────────────────────────────────────────────────
def test_defaults_are_20000_comments_and_300_seconds():
    env = {k: v for k, v in os.environ.items() if k not in ('MAX_COMMENTS', 'FETCH_TIMEOUT_SECONDS')}
    out = subprocess.run(
        [sys.executable, '-c', 'from src import config as c; print(c.MAX_COMMENTS, c.FETCH_TIMEOUT_SECONDS)'],
        cwd=BACKEND,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == ['20000', '300']


def test_20000_is_accepted_and_higher_values_are_clamped(monkeypatch):
    monkeypatch.setattr(schemas, 'MAX_COMMENTS', 20000)
    url = f'https://youtu.be/{VID}'
    assert schemas.AnalyzeRequest(url=url, max_comments=20000).max_comments == 20000
    assert schemas.AnalyzeRequest(url=url, max_comments=20001).max_comments == 20000
    assert schemas.AnalyzeRequest(url=url, max_comments=1_000_000).max_comments == 20000
    assert schemas.AnalyzeRequest(url=url, max_comments=1).max_comments == 10


def test_page_buffer_holds_a_full_run():
    assert YF.page_buffer_size(20000) == 202  # 200 pages + error + end marker
    assert YF.page_buffer_size(150) == 4
    assert YF.page_buffer_size(0) == 3


# ── Fetching no longer waits for the model ──────────────────────────────────
def test_fetch_finishes_without_a_reader(patch_api):  # noqa: F811
    patch_api(FakeSession(n_pages=250))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=20000, order='time', fetch_timeout=5)
    job.thread.join(timeout=5)  # nothing reads the queue meanwhile
    assert not job.thread.is_alive(), 'fetch blocked on a full buffer'
    assert job.status == {'stop_reason': 'max_reached', 'fetched': 20000}
    assert len(_drain(job)) == 20000


def test_slow_model_does_not_cause_fetch_timeout(patch_api, monkeypatch):  # noqa: F811
    """The model takes longer than the fetch time limit; fetching still completes."""
    pred, _ = _stub_predictor(monkeypatch)
    model, proba = pred._main, pred._main.proba

    def slow(texts):
        time.sleep(0.05)  # 60 pages x 0.05 s = 3 s, three times the 1 s limit
        return proba(texts)

    monkeypatch.setattr(model, 'proba', slow)
    patch_api(FakeSession(n_pages=100))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=6000, order='time', fetch_timeout=1)
    t0 = time.time()
    r = pred.analyze_video_pipelined(job.pages, job.metadata, mode='muril', on_stop=job.stop)
    assert time.time() - t0 > 1
    assert job.status['stop_reason'] == 'max_reached'
    assert r.fetched_count == 6000 and r.analyzed_count + sum(r.skipped.values()) == 6000


# ── Cancel with a full buffer ───────────────────────────────────────────────
def test_cancel_with_a_full_buffer_stops_quickly(patch_api, monkeypatch):  # noqa: F811
    pred, _ = _stub_predictor(monkeypatch)
    patch_api(FakeSession(n_pages=200))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=20000, order='time')
    job.thread.join(timeout=5)
    assert job.pages.qsize() == 201  # 200 pages + end marker, all waiting

    pages = []
    t0 = time.time()
    with pytest.raises(AnalysisCancelled):
        pred.analyze_video_pipelined(
            job.pages,
            job.metadata,
            mode='muril',
            on_stop=job.stop,
            on_progress=lambda event, counts: pages.append(counts['fetched']),
            should_stop=lambda: len(pages) >= 2,
        )
    assert time.time() - t0 < 1
    assert max(pages) <= 200  # stopped after the first page, not after the buffer
    assert job.stop_event.is_set()


class SlowSession(FakeSession):
    """Like FakeSession, but each page takes a while, so the fetch is still running."""

    def get(self, url, params=None, timeout=None):
        time.sleep(0.05)
        return super().get(url, params, timeout)


def test_cancel_stops_a_running_fetch(patch_api, monkeypatch):  # noqa: F811
    pred, _ = _stub_predictor(monkeypatch)
    patch_api(SlowSession(n_pages=200))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=20000, order='time')
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    with pytest.raises(AnalysisCancelled):
        pred.analyze_video_pipelined(
            job.pages, job.metadata, mode='muril', on_stop=job.stop, should_stop=cancel.is_set
        )
    job.thread.join(timeout=2)
    assert not job.thread.is_alive()
    assert job.status['stop_reason'] == 'cancelled' and job.status['fetched'] < 20000


# ── Stored-comment cap ──────────────────────────────────────────────────────
def _rows(n):
    return [{'index': i} for i in range(n)]


def test_stored_comments_are_capped_oldest_first():
    store = JobStore(max_running=1, max_stored=50, max_stored_comments=100)
    a = store.add_finished({}, _rows(40))
    b = store.add_finished({}, _rows(40))
    assert store.get(a.id) and store.get(b.id)  # 80 rows: under the cap
    c = store.add_finished({}, _rows(40))  # 120 rows: the oldest goes
    assert store.get(a.id) is None
    assert store.get(b.id) and store.get(c.id)


def test_newest_job_is_kept_even_above_the_cap():
    store = JobStore(max_running=1, max_stored=50, max_stored_comments=100)
    old = store.add_finished({}, _rows(10))
    big = store.add_finished({}, _rows(500))
    assert store.get(old.id) is None
    assert store.get(big.id) is not None and len(store.get(big.id).comments) == 500


def test_cap_applies_when_a_job_finishes():
    store = JobStore(max_running=1, max_stored=50, max_stored_comments=100)
    old = store.add_finished({}, _rows(80))
    job = store.submit(lambda job: job.finish({}, _rows(80)))
    for _ in range(100):
        if job.finished:
            break
        time.sleep(0.02)
    time.sleep(0.05)  # cleanup runs right after finish
    assert old.id not in store._jobs and job.id in store._jobs
