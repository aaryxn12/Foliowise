"""Per-IP rate limits: cap how often one network can call the expensive endpoints.

Sessions alone can't cap spending: anyone can create a new session for free and get
another 30 messages. A limit keyed by the caller's IP address holds across sessions.

Known limits of this version (fine for a demo, revisited in milestone 9):
- In memory, so each server instance counts separately and a restart resets counts.
- Behind CloudFront the caller's IP arrives in a header, not as the connection's IP.
- Many people can share one IP (an office, a mobile network), so limits are generous.
"""

import time
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import Depends, HTTPException, Request, status

MINUTE = 60.0
HOUR = 60 * MINUTE


class RateLimiter:
    """At most `limit` requests per `window` seconds for each key (an IP address).

    A sliding window: it remembers when each recent request happened and forgets
    the ones older than `window`. `clock` is injectable so tests can move time.
    """

    def __init__(
        self, limit: int, window: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit = limit
        self.window = window
        self.clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)  # key -> request times

    def allow(self, key: str) -> bool:
        """Record a request from `key` and say whether it is within the limit."""
        now = self.clock()
        hits = self._hits[key]
        while hits and hits[0] <= now - self.window:
            hits.popleft()  # older than the window: no longer counts
        if len(hits) >= self.limit:
            return False  # refused requests aren't recorded
        hits.append(now)
        return True

    def reset(self) -> None:
        """Forget every request (for tests)."""
        self._hits.clear()


def limited(limiter: RateLimiter):
    """A dependency that refuses a request with 429 when its IP is over `limiter`.

    Use it in a route decorator: @app.post(..., dependencies=[limited(chat_limiter)]).
    """

    def check(request: Request) -> None:
        ip = request.client.host if request.client else "unknown"
        if not limiter.allow(ip):
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "Too many requests from your network. Please wait a minute and try again.",
                headers={"Retry-After": str(int(limiter.window))},
            )

    return Depends(check)
