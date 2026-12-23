"""Public deployment limits (limits.py, app.py): comments per analysis, analyses per visitor
per hour (visitor address behind a proxy), the daily YouTube budget and one analysis at a
time. All are off unless set, so a local server is unchanged."""

import datetime as dt
import os
import subprocess
import sys
import threading

import pytest
from fastapi.testclient import TestClient
from test_fetcher import VID, FakeSession, _drain
from test_jobs import _fake_predictor

import app as A
import schemas
from jobs import JobStore
from limits import DailyQuota, QuotaExhausted, RateLimiter, client_ip, pacific_date, units_for
from src import youtube_fetcher as YF

URL = f'https://youtu.be/{VID}'
BACKEND = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'backend')
LIMIT_VARS = (
    'MAX_COMMENTS',
    'PUBLIC_MAX_COMMENTS',
    'RATE_LIMIT_PER_HOUR',
    'TRUSTED_PROXY_HOPS',
    'YOUTUBE_DAILY_QUOTA',
    'MAX_CONCURRENT_JOBS',
    'SSE_MAX_STREAM_SECONDS',
    'MODEL_BASE_URL',
)


def _config_in_fresh_process(**env):
    clean = {k: v for k, v in os.environ.items() if k not in LIMIT_VARS}
    code = (
        'from src import config as c; print(c.COMMENT_LIMIT, c.RATE_LIMIT_PER_HOUR, c.TRUSTED_PROXY_HOPS, '
        'c.YOUTUBE_DAILY_QUOTA, c.MAX_CONCURRENT_JOBS, c.SSE_MAX_STREAM_SECONDS, repr(c.MODEL_BASE_URL))'
    )
    out = subprocess.run(
        [sys.executable, '-c', code],
        cwd=BACKEND,
        env={**clean, **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.split()


def test_limits_are_off_by_default():
    # 20,000 comments, no hourly limit, header ignored, no budget, 2 analyses at once, no stream cap
    assert _config_in_fresh_process() == ['20000', '0', '0', '0', '2', '0', "''"]


def test_online_settings_are_read():
    got = _config_in_fresh_process(
        PUBLIC_MAX_COMMENTS='5000',
        RATE_LIMIT_PER_HOUR='5',
        TRUSTED_PROXY_HOPS='1',
        YOUTUBE_DAILY_QUOTA='9000',
        MAX_CONCURRENT_JOBS='1',
        SSE_MAX_STREAM_SECONDS='200',
    )
    assert got == ['5000', '5', '1', '9000', '1', '200', "''"]


def test_quota_setting_stays_below_youtubes_10000():
    assert _config_in_fresh_process(YOUTUBE_DAILY_QUOTA='20000')[3] == '9999'


def test_public_max_never_raises_the_local_cap():
    assert _config_in_fresh_process(PUBLIC_MAX_COMMENTS='50000')[0] == '20000'


# ── Visitor address ─────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    'peer, xff, hops, want',
    [
        ('203.0.113.9', None, 0, '203.0.113.9'),
        ('10.0.0.2', '198.51.100.7', 0, '10.0.0.2'),  # no trusted proxy: the header is ignored
        ('10.0.0.2', '198.51.100.7', 1, '198.51.100.7'),
        # A visitor sends their own header; the proxy appends the real address on the right.
        ('10.0.0.2', '1.2.3.4, 198.51.100.7', 1, '198.51.100.7'),
        ('10.0.0.2', '1.2.3.4, 198.51.100.7, 10.0.0.9', 2, '198.51.100.7'),
        ('10.0.0.2', '198.51.100.7', 2, '198.51.100.7'),  # fewer entries than proxies
        ('10.0.0.2', 'not-an-ip', 1, '10.0.0.2'),
        ('10.0.0.2', '', 1, '10.0.0.2'),
        ('10.0.0.2', '2001:db8:1:2:aaaa::1', 1, '2001:db8:1:2::/64'),  # one IPv6 visitor = one /64
        ('10.0.0.2', '[2001:db8:1:2:bbbb::9]', 1, '2001:db8:1:2::/64'),
        ('::ffff:198.51.100.7', None, 0, '198.51.100.7'),
        (None, None, 0, 'unknown'),
    ],
)
def test_client_ip(peer, xff, hops, want):
    assert client_ip(peer, xff, hops) == want


# ── Hourly limit ────────────────────────────────────────────────────────────
def test_rate_limiter_rolling_hour():
    now = [1000.0]
    r = RateLimiter(2, clock=lambda: now[0])
    assert r.retry_after('a') == 0
    r.record('a')
    now[0] += 600
    r.record('a')
    assert r.retry_after('a') == 3000  # the first one leaves the window in 50 minutes
    assert r.retry_after('b') == 0  # other visitors are not affected
    now[0] += 3000
    assert r.retry_after('a') == 0


def test_rate_limiter_off_and_memory_bound(monkeypatch):
    off = RateLimiter(0)
    for _ in range(100):
        off.record('a')
    assert off.retry_after('a') == 0 and not off._hits
    monkeypatch.setattr(RateLimiter, 'MAX_KEYS', 3)
    r = RateLimiter(1)
    for k in 'abcde':
        r.record(k)
    assert list(r._hits) == ['c', 'd', 'e']


# ── Daily YouTube budget ────────────────────────────────────────────────────
@pytest.mark.parametrize(
    'utc, want',
    [
        ('2026-12-23T07:59', '2026-12-22'),  # winter: UTC-8
        ('2026-12-23T08:00', '2026-12-23'),
        ('2026-07-01T06:59', '2026-06-30'),  # summer: UTC-7
        ('2026-07-01T07:00', '2026-07-01'),
        ('2026-03-08T09:59', '2026-03-08'),  # DST starts 2026-03-08 at 10:00 UTC
        ('2026-03-08T10:00', '2026-03-08'),
        ('2026-11-01T08:59', '2026-11-01'),  # DST ends 2026-11-01 at 09:00 UTC
        ('2026-11-02T07:30', '2026-11-01'),
        ('2026-11-02T08:00', '2026-11-02'),
    ],
)
def test_pacific_date(utc, want):
    now = dt.datetime.fromisoformat(utc).replace(tzinfo=dt.timezone.utc)
    assert pacific_date(now).isoformat() == want


def test_units_for():
    assert units_for(100) == 5 and units_for(5000) == 54 and units_for(20000) == 204


def test_quota_reserve_spend_release_and_new_day():
    now = [dt.datetime(2026, 12, 23, 12, tzinfo=dt.timezone.utc)]
    q = DailyQuota(20, now=lambda: now[0])
    a = q.reserve(12)
    with pytest.raises(QuotaExhausted):
        q.reserve(9)  # 12 promised + 9 > 20
    for _ in range(5):
        assert a.spend()
    a.release()  # 7 reserved but not used go back
    assert (q.used, q.reserved, q.remaining()) == (5, 0, 15)
    b = q.reserve(15)
    for _ in range(15):
        assert b.spend()
    assert not b.spend()  # over the reservation and the budget: nothing is sent
    assert q.used == 20
    now[0] += dt.timedelta(days=1)
    assert q.remaining() == 20


def test_quota_extra_requests_need_budget():
    q = DailyQuota(10)
    a = q.reserve(2)
    assert all(a.spend() for _ in range(10))  # retries past the reservation, while budget lasts
    assert not a.spend()
    assert q.used == 10


def test_quota_off():
    q = DailyQuota(0)
    r = q.reserve(10**6)
    assert r.spend() and q.remaining() is None


def test_fetch_stops_when_the_budget_is_spent(monkeypatch):
    monkeypatch.setattr(
        YF, 'get_video_metadata', lambda vid, key: {'video_id': vid, 'title': 't', 'comment_count': 10**6}
    )
    session = FakeSession(n_pages=50)
    monkeypatch.setattr(YF.requests, 'Session', lambda: session)
    q = DailyQuota(4)
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=5000, on_request=q.reserve(4).spend)
    with pytest.raises(YF.YouTubeAPIError, match='allowance for today') as ei:
        _drain(job)
    assert ei.value.status_code == 503
    assert session.calls == 3 and q.used == 4  # video details + 3 pages, then nothing more is sent


def test_every_page_request_is_counted(monkeypatch):
    monkeypatch.setattr(YF, 'BACKOFF_BASE_S', 0.01)
    monkeypatch.setattr(
        YF, 'get_video_metadata', lambda vid, key: {'video_id': vid, 'title': 't', 'comment_count': 300}
    )
    session = FakeSession(n_pages=3, fail_first=1)  # one retried page
    monkeypatch.setattr(YF.requests, 'Session', lambda: session)
    q = DailyQuota(100)
    r = q.reserve(units_for(300))
    job = YF.fetch_comments_pipelined(VID, 'k', max_comments=300, on_request=r.spend)
    assert len(_drain(job)) == 300
    assert q.used == 1 + session.calls == 5


# ── Through the API ─────────────────────────────────────────────────────────
@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(A, 'get_predictor', _fake_predictor)
    monkeypatch.setattr(A, 'DEMO_MODE', True)
    monkeypatch.setattr(A, 'JOBS', JobStore(max_running=2))
    monkeypatch.setattr(A, 'RATE', RateLimiter(0))
    monkeypatch.setattr(A, 'QUOTA', DailyQuota(0))
    return TestClient(A.app, raise_server_exceptions=False)


def _wait_done(client, job_id):
    with client.stream('GET', f'/api/jobs/{job_id}/events') as r:
        for _ in r.iter_lines():
            pass


def test_health_reports_the_comment_maximum(client, monkeypatch):
    h = client.get('/api/health').json()
    assert h['max_comments'] == 20000 and h['analyses_per_hour'] is None
    monkeypatch.setattr(A, 'COMMENT_LIMIT', 5000)
    monkeypatch.setattr(A, 'RATE', RateLimiter(5))
    h = client.get('/api/health').json()
    assert h['max_comments'] == 5000 and h['analyses_per_hour'] == 5


def test_public_max_clamps_requests(monkeypatch):
    monkeypatch.setattr(schemas, 'MAX_COMMENTS', 5000)
    assert schemas.AnalyzeRequest(url=URL, max_comments=20000).max_comments == 5000
    assert schemas.AnalyzeRequest(url=URL, max_comments=4000).max_comments == 4000


def test_hourly_limit_per_visitor_behind_a_proxy(client, monkeypatch):
    monkeypatch.setattr(A, 'RATE', RateLimiter(2))
    monkeypatch.setattr(A._cfg, 'TRUSTED_PROXY_HOPS', 1)
    me = {'X-Forwarded-For': '198.51.100.7'}
    for _ in range(2):
        r = client.post('/api/jobs', json={'url': URL, 'max_comments': 100}, headers=me)
        assert r.status_code == 202
        _wait_done(client, r.json()['job_id'])
    r = client.post('/api/jobs', json={'url': URL, 'max_comments': 100}, headers=me)
    assert r.status_code == 429
    assert 'You have started 2 analyses in the last hour' in r.json()['error']
    assert 0 < int(r.headers['Retry-After']) <= 3600
    # A made-up address in front of the real one does not help: the proxy's entry is used.
    spoof = {'X-Forwarded-For': '1.2.3.4, 198.51.100.7'}
    assert client.post('/api/jobs', json={'url': URL}, headers=spoof).status_code == 429
    assert client.post('/api/analyze', json={'url': URL}, headers=me).status_code == 429
    other = {'X-Forwarded-For': '198.51.100.8'}
    assert client.post('/api/jobs', json={'url': URL, 'max_comments': 100}, headers=other).status_code == 202


def test_refused_requests_do_not_count(client, monkeypatch):
    monkeypatch.setattr(A, 'RATE', RateLimiter(1))
    assert client.post('/api/jobs', json={'url': 'not a link'}).status_code == 400
    assert client.post('/api/jobs', json={'url': URL, 'max_comments': 100}).status_code == 202


def test_one_analysis_at_a_time(client, monkeypatch):
    monkeypatch.setattr(A, 'JOBS', JobStore(max_running=1))
    release = threading.Event()
    real = A.run_analysis

    def slow(request, **kw):
        release.wait(5)
        return real(request, **kw)

    monkeypatch.setattr(A, 'run_analysis', slow)
    first = client.post('/api/jobs', json={'url': URL, 'max_comments': 100})
    assert first.status_code == 202
    for path in ('/api/jobs', '/api/analyze'):
        r = client.post(path, json={'url': URL, 'max_comments': 100})
        assert r.status_code == 429
        assert r.json()['error'] == (
            'Another analysis is running. This server runs one at a time, so please try again in a minute.'
        )
        assert r.headers['Retry-After'] == '30'
    release.set()
    _wait_done(client, first.json()['job_id'])
    assert client.post('/api/analyze', json={'url': URL, 'max_comments': 100}).status_code == 200


def test_sync_analysis_holds_the_slot(client, monkeypatch):
    monkeypatch.setattr(A, 'JOBS', JobStore(max_running=1))
    started, release = threading.Event(), threading.Event()
    real = A.run_analysis

    def slow(request, **kw):
        started.set()
        release.wait(5)
        return real(request, **kw)

    monkeypatch.setattr(A, 'run_analysis', slow)
    t = threading.Thread(target=lambda: client.post('/api/analyze', json={'url': URL, 'max_comments': 100}))
    t.start()
    assert started.wait(5)
    assert client.post('/api/jobs', json={'url': URL}).status_code == 429
    release.set()
    t.join(5)
    assert client.post('/api/jobs', json={'url': URL, 'max_comments': 100}).status_code == 202


def test_daily_budget_refuses_before_fetching(client, monkeypatch):
    monkeypatch.setattr(A, 'DEMO_MODE', False)
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', 'test-key-123')
    monkeypatch.setattr(A, 'QUOTA', DailyQuota(20))
    called = []
    monkeypatch.setattr(YF, 'get_video_metadata', lambda *a: called.append(1))
    r = client.post('/api/jobs', json={'url': URL, 'max_comments': 5000})  # needs 54 units
    assert r.status_code == 503
    assert r.json()['error'].startswith('This server has used its YouTube allowance for today.')
    assert not called and A.QUOTA.reserved == 0


class WordySession(FakeSession):
    """FakeSession with invented comments that have words in them."""

    def get(self, url, params=None, timeout=None):
        resp = super().get(url, params, timeout)
        for i, item in enumerate(resp.json().get('items', [])):
            item['snippet']['topLevelComment']['snippet']['textDisplay'] = f'really good video number {i}'
        return resp


def test_budget_is_returned_when_the_analysis_ends(client, monkeypatch):
    monkeypatch.setattr(A, 'DEMO_MODE', False)
    monkeypatch.setattr(A, 'YOUTUBE_API_KEY', 'test-key-123')
    monkeypatch.setattr(A, 'QUOTA', DailyQuota(100))
    monkeypatch.setattr(
        YF, 'get_video_metadata', lambda vid, key: {'video_id': vid, 'title': 't', 'comment_count': 200}
    )
    session = WordySession(n_pages=2)
    monkeypatch.setattr(YF.requests, 'Session', lambda: session)
    r = client.post('/api/jobs', json={'url': URL, 'max_comments': 1000})  # reserves 14
    assert r.status_code == 202
    _wait_done(client, r.json()['job_id'])
    st = client.get(f"/api/jobs/{r.json()['job_id']}").json()
    assert st['state'] == 'done', st['error']
    assert (A.QUOTA.used, A.QUOTA.reserved) == (3, 0)  # video details + 2 pages
