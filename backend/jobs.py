"""
jobs.py — in-process analysis jobs for live progress (PLAN 5.4, lightweight).

No Redis, queue service or database: one server process, a small thread pool,
and an in-memory store. Each job keeps the list of events it has emitted, so a
Server-Sent Events client can (re)connect at any time and replay from the
last event it saw (Last-Event-ID). Finished jobs and their per-comment results
are kept for JOB_TTL_SECONDS, at most MAX_STORED_JOBS of them and at most
MAX_STORED_COMMENTS comment rows in all (oldest finished jobs go first; the
most recently finished job is always kept).

Job ids are random and unguessable: knowing an id is what lets a client read
that job's results.

max_running counts background jobs and synchronous analyses (POST /api/analyze,
run inside slot()) together, so MAX_CONCURRENT_JOBS=1 means one analysis at a
time on the whole server.
"""

import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Tuple

TERMINAL_EVENTS = ('done', 'failed', 'cancelled')


class JobsBusy(Exception):
    """All job slots are in use; the client should retry later (HTTP 429)."""


class Job:
    def __init__(self, job_id: str):
        self.id = job_id
        self.created = time.time()
        self.finished_at: Optional[float] = None
        self.state = 'queued'  # queued | running | done | failed | cancelled
        self.events: List[Tuple[int, str, Dict[str, Any]]] = []
        self.result: Optional[Dict[str, Any]] = None  # AnalyzeResponse as a dict
        self.comments: List[Dict[str, Any]] = []  # CommentItem dicts
        self.error: Optional[Dict[str, Any]] = None  # {'status': int, 'error': str}
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()

    # ── Events ────────────────────────────────────────────────────────────
    def emit(self, event: str, data: Dict[str, Any]) -> None:
        with self._lock:
            if self.finished:
                return  # nothing after a terminal event
            self.events.append((len(self.events), event, data))
            if event in TERMINAL_EVENTS:
                self.state = event
                self.finished_at = time.time()

    def events_since(self, first_id: int) -> List[Tuple[int, str, Dict[str, Any]]]:
        with self._lock:
            return self.events[max(first_id, 0) :]

    @property
    def finished(self) -> bool:
        return self.finished_at is not None

    # ── Outcomes ──────────────────────────────────────────────────────────
    def finish(self, result: Dict[str, Any], comments: List[Dict[str, Any]]) -> None:
        self.result, self.comments = result, comments
        self.emit('done', result)

    def fail(self, status: int, message: str) -> None:
        self.error = {'status': status, 'error': message}
        self.emit('failed', self.error)

    def cancel(self) -> None:
        self.cancel_event.set()


class JobStore:
    def __init__(
        self,
        max_running: int = 2,
        ttl_s: int = 1800,
        max_stored: int = 50,
        max_stored_comments: int = 100_000,
    ):
        self.max_running = max(1, max_running)
        self.ttl_s, self.max_stored = ttl_s, max_stored
        self.max_stored_comments = max_stored_comments
        self._jobs: Dict[str, Job] = {}
        self._sync_running = 0  # synchronous analyses inside slot()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=self.max_running, thread_name_prefix='job')

    def _cleanup(self) -> None:
        now = time.time()
        for jid in [j.id for j in self._jobs.values() if j.finished and now - j.finished_at > self.ttl_s]:
            del self._jobs[jid]
        finished = sorted((j for j in self._jobs.values() if j.finished), key=lambda j: j.finished_at)
        for j in finished[: max(0, len(self._jobs) - self.max_stored)]:
            del self._jobs[j.id]
        # Memory cap on stored comment rows: drop the oldest finished jobs, but
        # never the most recently finished one (its user is about to read it).
        finished = sorted((j for j in self._jobs.values() if j.finished), key=lambda j: j.finished_at)
        total = sum(len(j.comments) for j in finished)
        for j in finished[:-1]:
            if total <= self.max_stored_comments:
                break
            total -= len(j.comments)
            del self._jobs[j.id]

    def _busy(self) -> bool:
        running = sum(not j.finished for j in self._jobs.values()) + self._sync_running
        return running >= self.max_running

    @contextmanager
    def slot(self):
        """Hold a slot while a synchronous analysis runs. Raises JobsBusy if every slot is taken."""
        with self._lock:
            self._cleanup()
            if self._busy():
                raise JobsBusy()
            self._sync_running += 1
        try:
            yield
        finally:
            with self._lock:
                self._sync_running -= 1

    def _new(self) -> Job:
        job = Job(secrets.token_urlsafe(12))
        self._jobs[job.id] = job
        return job

    def submit(self, work: Callable[[Job], None]) -> Job:
        """Run work(job) on the pool. Raises JobsBusy if every slot is taken."""
        with self._lock:
            self._cleanup()
            if self._busy():
                raise JobsBusy()
            job = self._new()

        def run():
            job.state = 'running'
            try:
                work(job)
            finally:
                if not job.finished:  # work() must end with finish/fail/cancelled
                    job.fail(500, 'Internal server error')
                with self._lock:  # apply the limits now, not at the next request
                    self._cleanup()

        self._pool.submit(run)
        return job

    def add_finished(self, result: Dict[str, Any], comments: List[Dict[str, Any]]) -> Job:
        """Store the results of a synchronous analysis (POST /api/analyze)."""
        with self._lock:
            self._cleanup()
            job = self._new()
        job.finish(result, comments)
        with self._lock:
            self._cleanup()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            self._cleanup()
            return self._jobs.get(job_id)
