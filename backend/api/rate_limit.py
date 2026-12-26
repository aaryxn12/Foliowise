"""Per-IP rate limits: cap how often one network can call the expensive endpoints.

Sessions alone can't cap spending: anyone can create a new session for free and get
another 30 messages. A limit keyed by the caller's IP address holds across sessions.

Two limiters with the same `allow()` method:
- RateLimiter (sliding window, in memory) on your Mac and in tests.
- DynamoDBRateLimiter (fixed window, a shared counter) on AWS, so every Lambda copy
  counts against the same limit. Chosen by make_limiter when APP_TABLE is set.

Known limits: behind CloudFront the caller's IP arrives in a header, not as the
connection's IP (fixed in step 3). Many people can share one IP (an office, a mobile
network), so limits are generous.
"""

import os
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Protocol

from fastapi import Depends, HTTPException, Request, status

MINUTE = 60.0
HOUR = 60 * MINUTE


class Limiter(Protocol):
    """What the API needs from a rate limiter."""

    window: float

    def allow(self, key: str) -> bool:
        """Record a request from `key` and say whether it is within the limit."""
        ...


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


class DynamoDBRateLimiter:
    """At most `limit` requests per fixed window for each key, counted in DynamoDB.

    A fixed window: one counter per key per window ("chat#1.2.3.4#1766728800"),
    raised by one atomic "add 1 if below the limit". One write and no reads per
    request, which a sliding window (every request's time) can't match in a database.
    The trade-off: a burst across a boundary (end of one window, start of the next)
    can briefly reach twice the limit.
    """

    def __init__(
        self,
        table_name: str,
        name: str,
        limit: int,
        window: float,
        clock: Callable[[], float] = time.time,
    ) -> None:
        import boto3  # only needed on AWS

        self._table = boto3.resource("dynamodb").Table(table_name)
        self.name = name  # keeps each endpoint's counters apart
        self.limit = limit
        self.window = window
        self.clock = clock  # wall-clock time: every Lambda copy must agree on windows

    def allow(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        window_start = int(self.clock() // self.window * self.window)
        try:
            self._table.update_item(
                Key={"pk": f"rate#{self.name}#{key}#{window_start}"},
                UpdateExpression="ADD hits :one SET expires_at = :expires",
                ConditionExpression="attribute_not_exists(hits) OR hits < :limit",
                ExpressionAttributeValues={
                    ":one": 1,
                    ":limit": self.limit,
                    ":expires": window_start + int(2 * self.window),  # then deleted
                },
            )
        except ClientError as error:
            if error.response["Error"]["Code"] == "ConditionalCheckFailedException":
                return False
            raise
        return True


def make_limiter(name: str, limit: int, window: float) -> Limiter:
    """A shared DynamoDB limiter on AWS (APP_TABLE is set), in memory elsewhere."""
    table = os.environ.get("APP_TABLE")
    if table:
        return DynamoDBRateLimiter(table, name, limit, window)
    return RateLimiter(limit=limit, window=window)


def limited(limiter: Limiter):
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
