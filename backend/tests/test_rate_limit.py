"""The sliding-window rate limiter, with a fake clock so no test waits."""

from api.rate_limit import RateLimiter


class FakeClock:
    """A clock that only moves when the test says so."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def limiter(limit: int = 3, window: float = 60.0) -> tuple[RateLimiter, FakeClock]:
    clock = FakeClock()
    return RateLimiter(limit=limit, window=window, clock=clock), clock


def test_allows_up_to_the_limit_then_refuses():
    rate, _ = limiter(limit=3)
    assert [rate.allow("1.2.3.4") for _ in range(4)] == [True, True, True, False]


def test_each_ip_has_its_own_count():
    rate, _ = limiter(limit=1)
    assert rate.allow("1.1.1.1")
    assert rate.allow("2.2.2.2")
    assert not rate.allow("1.1.1.1")


def test_requests_older_than_the_window_stop_counting():
    rate, clock = limiter(limit=2, window=60)
    rate.allow("ip")
    clock.now += 30
    rate.allow("ip")
    assert not rate.allow("ip")  # 2 requests in the last 60 s
    clock.now += 31  # the first request is now 61 s old
    assert rate.allow("ip")


def test_a_refused_request_does_not_count():
    rate, clock = limiter(limit=1, window=60)
    rate.allow("ip")
    clock.now += 59
    assert not rate.allow("ip")  # refused at 59 s...
    clock.now += 2
    assert rate.allow("ip")  # ...so at 61 s only the first request had counted


def test_exactly_one_window_later_is_allowed():
    rate, clock = limiter(limit=1, window=60)
    rate.allow("ip")
    clock.now += 60
    assert rate.allow("ip")
