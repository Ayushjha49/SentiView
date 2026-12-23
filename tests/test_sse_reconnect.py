"""Live progress survives cut connections (Azure Container Apps ends requests after about
4 minutes). A real server runs behind a proxy that cuts every connection, often in the
middle of an event. The client reconnects the way a browser's EventSource does: it keeps
only complete events and sends the id of the last one as Last-Event-ID. Every event must
arrive exactly once, in order, and the analysis must still finish with its full result.
The second test has the server end its own streams early (SSE_MAX_STREAM_SECONDS)."""

import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from test_jobs import FakeTransformer

import app as A
import predictor as P
from jobs import JobStore
from limits import DailyQuota, RateLimiter

URL = 'https://youtu.be/dQw4w9WgXcQ'


class SlowTransformer(FakeTransformer):
    """A model slow enough that an analysis spans many cut connections."""

    def proba(self, texts):
        time.sleep(0.08)
        return super().proba(texts)


def _slow_predictor():
    pred = P.SentimentPredictor()
    pred._main = SlowTransformer()
    return pred


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(A, 'get_predictor', _slow_predictor)
    monkeypatch.setattr(A, 'DEMO_MODE', True)
    monkeypatch.setattr(A, 'JOBS', JobStore(max_running=1))
    monkeypatch.setattr(A, 'RATE', RateLimiter(0))
    monkeypatch.setattr(A, 'QUOTA', DailyQuota(0))
    monkeypatch.setattr(A, 'SSE_POLL_S', 0.02)
    port = _free_port()
    srv = uvicorn.Server(
        uvicorn.Config(A.app, host='127.0.0.1', port=port, log_level='warning', lifespan='off', ws='none')
    )
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    deadline = time.time() + 10
    while not srv.started:
        assert time.time() < deadline, 'server did not start'
        time.sleep(0.02)
    yield port
    srv.should_exit = True
    t.join(5)


class CuttingProxy:
    """TCP proxy that closes connection i after forwarding 250 * (i + 1) bytes to the client,
    so cuts land inside events, and later connections are long enough for the big final one."""

    def __init__(self, upstream_port):
        self.upstream = upstream_port
        self.sock = socket.socket()
        self.sock.bind(('127.0.0.1', 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.connections, self.cuts = 0, 0
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                client, _ = self.sock.accept()
            except OSError:
                return
            n = self.connections
            self.connections += 1
            threading.Thread(target=self._serve, args=(client, 250 * (n + 1)), daemon=True).start()

    def _serve(self, client, limit):
        up = socket.create_connection(('127.0.0.1', self.upstream))

        def to_upstream():
            try:
                while data := client.recv(65536):
                    up.sendall(data)
            except OSError:
                pass

        threading.Thread(target=to_upstream, daemon=True).start()
        sent = 0
        try:
            while data := up.recv(65536):
                if sent + len(data) >= limit:
                    client.sendall(data[: limit - sent])
                    self.cuts += 1
                    break
                client.sendall(data)
                sent += len(data)
        except OSError:
            pass
        finally:
            for s in (client, up):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                s.close()

    def close(self):
        self.sock.close()


def follow(base, events_url, max_connections=200):
    """EventSource semantics: dispatch an event only at its blank line; on any end of the
    connection before a final event, reconnect with Last-Event-ID."""
    got, last_id, connections = [], None, 0
    while connections < max_connections:
        connections += 1
        headers = {'Last-Event-ID': last_id} if last_id is not None else {}
        ev = {}
        try:
            with httpx.Client(timeout=10) as c, c.stream('GET', base + events_url, headers=headers) as r:
                assert r.status_code == 200
                for line in r.iter_lines():
                    if line == '':
                        if 'event' in ev:
                            got.append((int(ev['id']), ev['event'], json.loads(ev['data'])))
                            last_id = ev['id']
                            if ev['event'] in ('done', 'failed', 'cancelled'):
                                return got, connections
                        ev = {}
                    elif not line.startswith(':'):
                        k, _, v = line.partition(':')
                        ev[k] = v[1:] if v.startswith(' ') else v
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError):
            pass  # cut: the partial event in `ev` is dropped, as a browser does
        time.sleep(0.01)
    raise AssertionError(f'no final event after {connections} connections')


def _check_complete(port, job_id, got):
    ids = [i for i, _, _ in got]
    assert ids == list(range(len(ids))), 'events lost, repeated or out of order'
    job = A.JOBS.get(job_id)
    assert [(i, n) for i, n, _ in got] == [(i, n) for i, n, _ in job.events]
    name, result = got[-1][1], got[-1][2]
    assert name == 'done' and result == job.result
    page = httpx.get(f'http://127.0.0.1:{port}/api/jobs/{job_id}/comments', params={'page_size': 200}).json()
    assert page['total'] == result['analyzed_count'] == 2000
    return [n for _, n, _ in got]


def test_progress_survives_connections_cut_mid_event(server):
    proxy = CuttingProxy(server)
    base = f'http://127.0.0.1:{proxy.port}'
    try:
        r = httpx.post(f'http://127.0.0.1:{server}/api/jobs', json={'url': URL, 'max_comments': 2000})
        assert r.status_code == 202
        got, connections = follow(base, r.json()['events_url'])
    finally:
        proxy.close()
    names = _check_complete(server, r.json()['job_id'], got)
    assert names.count('classified') == 20  # one per page of 100
    assert connections >= 5 and proxy.cuts >= 4


def test_server_ends_long_streams_and_the_client_resumes(server, monkeypatch):
    monkeypatch.setattr(A._cfg, 'SSE_MAX_STREAM_SECONDS', 0.3)
    base = f'http://127.0.0.1:{server}'
    r = httpx.post(base + '/api/jobs', json={'url': URL, 'max_comments': 2000})
    assert r.status_code == 202
    got, connections = follow(base, r.json()['events_url'])
    _check_complete(server, r.json()['job_id'], got)
    assert connections >= 3  # the stream was closed by the server and reopened
