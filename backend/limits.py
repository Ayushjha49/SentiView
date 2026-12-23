"""
limits.py — limits for a public deployment: analyses per visitor per hour, and a daily
YouTube API quota budget. Both are off unless their setting is above 0 (src/config.py:
RATE_LIMIT_PER_HOUR, YOUTUBE_DAILY_QUOTA), so a local server behaves as before. The
other public limits live elsewhere: PUBLIC_MAX_COMMENTS in schemas.py and one analysis
at a time in jobs.py (MAX_CONCURRENT_JOBS=1).

One server process, so the counters are plain in-memory structures guarded by a lock.
They start again when the server restarts (see README, Deploying).

Visitor address (client_ip): behind a proxy every request comes from the proxy, and the
visitor's address is in X-Forwarded-For. A visitor can send that header too, with any
address in it, so only the entries appended by the proxies we run behind are trusted:
with TRUSTED_PROXY_HOPS=N the N-th entry from the right. With 0 the header is ignored.
IPv6 addresses are grouped by their /64 network, which one visitor usually controls.
Addresses are only kept in memory, as keys of the hourly counter, never logged.
"""

import datetime as dt
import ipaddress
import math
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, Optional

# ── Visitor address ─────────────────────────────────────────────────────────


def _normalise_ip(value: str) -> Optional[str]:
    try:
        ip = ipaddress.ip_address(value.strip().strip('[]'))
    except ValueError:
        return None
    if ip.version == 6:
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f'{ip}/64', strict=False))
    return str(ip)


def client_ip(peer: Optional[str], forwarded_for: Optional[str], trusted_hops: int) -> str:
    """The visitor's address (an IPv6 /64 network for IPv6), or 'unknown'.

    peer: the TCP peer address (request.client.host). forwarded_for: the X-Forwarded-For
    header. trusted_hops: how many proxies in front of the server append to that header."""
    if trusted_hops > 0 and forwarded_for:
        entries = [e.strip() for e in forwarded_for.split(',') if e.strip()]
        if entries:
            # Fewer entries than trusted proxies: all of them were added by our proxies.
            candidate = entries[-trusted_hops] if len(entries) >= trusted_hops else entries[0]
            ip = _normalise_ip(candidate)
            if ip:
                return ip
    return _normalise_ip(peer or '') or 'unknown'


# ── Analyses per visitor per hour ───────────────────────────────────────────


class RateLimiter:
    """At most `limit` analyses per key in any rolling `window_s` seconds (0 = no limit)."""

    MAX_KEYS = 10_000  # memory bound: the least recently seen keys are forgotten first

    def __init__(self, limit: int, window_s: float = 3600, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window_s, self.clock = max(0, limit), window_s, clock
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def _recent(self, key: str, now: float) -> Deque[float]:
        hits = self._hits.get(key)
        if hits is None:
            return deque()
        while hits and now - hits[0] >= self.window_s:
            hits.popleft()
        if not hits:
            del self._hits[key]
        return hits

    def retry_after(self, key: str) -> int:
        """0 if `key` may start an analysis now, else whole seconds until it may."""
        if not self.enabled:
            return 0
        with self._lock:
            now = self.clock()
            hits = self._recent(key, now)
            if len(hits) < self.limit:
                return 0
            return max(1, math.ceil(self.window_s - (now - hits[0])))

    def record(self, key: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            now = self.clock()
            hits = self._recent(key, now)
            hits.append(now)
            self._hits.pop(key, None)
            self._hits[key] = hits  # most recently seen last
            while len(self._hits) > self.MAX_KEYS:
                del self._hits[next(iter(self._hits))]


# ── Daily YouTube quota budget ──────────────────────────────────────────────


def _nth_sunday(year: int, month: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=(6 - first.weekday()) % 7 + 7 * (n - 1))


def pacific_date(now_utc: dt.datetime) -> dt.date:
    """The date in US Pacific time, when YouTube's daily quota resets. US daylight saving
    rules (second Sunday of March to first Sunday of November, at 2:00 local time) are
    written out here so the result does not depend on the system's time zone files."""
    now_utc = now_utc.astimezone(dt.timezone.utc).replace(tzinfo=None)
    year = now_utc.year
    dst_start = dt.datetime.combine(_nth_sunday(year, 3, 2), dt.time(10))  # 2:00 PST = 10:00 UTC
    dst_end = dt.datetime.combine(_nth_sunday(year, 11, 1), dt.time(9))  # 2:00 PDT = 9:00 UTC
    offset = -7 if dst_start <= now_utc < dst_end else -8
    return (now_utc + dt.timedelta(hours=offset)).date()


class QuotaExhausted(Exception):
    """The day's YouTube budget cannot cover this request."""


def units_for(max_comments: int) -> int:
    """Units an analysis may spend: 1 for the video's details, 1 per page of 100 comment
    threads, and 3 spare for retried pages (each retried request costs again)."""
    return 1 + math.ceil(max(int(max_comments), 1) / 100) + 3


class DailyQuota:
    """Counts YouTube API units against a daily budget (0 = no budget).

    An analysis reserves units_for(max_comments) before it starts, so two analyses can
    never promise the same units, and every request it sends is counted with spend().
    spend() refuses a request that would go over the budget, so the budget holds even
    if an analysis needs more requests than it reserved. release() returns what a
    finished analysis reserved but did not use."""

    def __init__(
        self, budget: int, now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc)
    ):
        self.budget, self.now = max(0, budget), now
        self._day: Optional[dt.date] = None
        self.used = 0  # units sent today
        self.reserved = 0  # units promised to running analyses and not sent yet
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.budget > 0

    def _roll(self) -> None:
        today = pacific_date(self.now())
        if today != self._day:
            self._day, self.used = today, 0
            # Reservations of analyses still running carry over; their units count today.

    def reserve(self, units: int) -> 'Reservation':
        if not self.enabled:
            return Reservation(self, 0)
        with self._lock:
            self._roll()
            if self.used + self.reserved + units > self.budget:
                raise QuotaExhausted()
            self.reserved += units
            return Reservation(self, units)

    def remaining(self) -> Optional[int]:
        if not self.enabled:
            return None
        with self._lock:
            self._roll()
            return max(0, self.budget - self.used - self.reserved)


class Reservation:
    """Units reserved by one analysis. spend() before each YouTube request; release() at the end."""

    def __init__(self, quota: DailyQuota, units: int):
        self.quota, self.left = quota, units

    def spend(self, units: int = 1) -> bool:
        """Count a request about to be sent. False (send nothing) if the budget is used up."""
        q = self.quota
        if not q.enabled:
            return True
        with q._lock:
            q._roll()
            from_reserved = min(units, self.left)
            extra = units - from_reserved
            if extra and q.used + q.reserved + extra > q.budget:
                return False
            self.left -= from_reserved
            q.reserved -= from_reserved
            q.used += units
            return True

    def release(self) -> None:
        q = self.quota
        with q._lock:
            q.reserved -= self.left
            self.left = 0
