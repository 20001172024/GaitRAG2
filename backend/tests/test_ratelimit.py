"""Tests for the /ask rate limiter."""

from fastapi.testclient import TestClient

from app.api import ratelimit
from app.api.ratelimit import RateLimiter, client_key


def test_per_client_limit_uses_a_sliding_hour() -> None:
    rl = RateLimiter(per_client_per_hour=2, global_per_day=0)
    assert rl.check("a", now=0) is None
    assert rl.check("a", now=10) is None
    assert "last hour" in rl.check("a", now=20)
    assert rl.check("b", now=20) is None  # other clients unaffected
    assert rl.check("a", now=3601) is None  # first request has left the window


def test_global_daily_budget() -> None:
    rl = RateLimiter(per_client_per_hour=0, global_per_day=2)
    assert rl.check("a", now=0) is None and rl.check("b", now=1) is None
    assert "daily" in rl.check("c", now=2)
    assert rl.check("c", now=86401) is None


def test_refused_requests_do_not_consume_budget() -> None:
    rl = RateLimiter(per_client_per_hour=1, global_per_day=2)
    rl.check("a", now=0)
    rl.check("a", now=1)  # refused
    assert rl.check("b", now=2) is None  # global budget still has room


def _request(headers: dict[str, str], peer: str = "10.0.0.1"):
    from starlette.requests import Request

    return Request(
        {
            "type": "http",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "client": (peer, 1),
        }
    )


def test_client_key_ignores_forwarded_for_by_default() -> None:
    # A visitor can send any X-Forwarded-For; with no trusted proxy, use the peer.
    assert client_key(_request({"X-Forwarded-For": "1.2.3.4"})) == "10.0.0.1"


def test_client_key_counts_trusted_hops_from_the_right() -> None:
    req = _request({"X-Forwarded-For": "6.6.6.6, 203.0.113.7"})  # 6.6.6.6 is spoofed
    assert client_key(req, forwarded_hops=1) == "203.0.113.7"
    assert client_key(req, forwarded_hops=2) == "6.6.6.6"
    assert client_key(req, forwarded_hops=3) == "10.0.0.1"  # too few entries: peer


def test_client_key_prefers_the_proxy_set_client_ip_header() -> None:
    req = _request({"CF-Connecting-IP": "198.51.100.4", "X-Forwarded-For": "6.6.6.6"})
    assert client_key(req, "CF-Connecting-IP", forwarded_hops=1) == "198.51.100.4"
    # Header configured but missing: fall back to X-Forwarded-For hops.
    assert client_key(_request({"X-Forwarded-For": "6.6.6.6"}), "CF-Connecting-IP", 1) == "6.6.6.6"


def test_ask_limit_uses_the_configured_client_ip_header(monkeypatch) -> None:
    from app.api.ask import _llm_or_503
    from app.config import get_settings
    from app.main import app
    from app.rag.llm import FakeLLM

    monkeypatch.setenv("CLIENT_IP_HEADER", "CF-Connecting-IP")
    get_settings.cache_clear()
    monkeypatch.setattr(ratelimit, "_limiter", RateLimiter(per_client_per_hour=1, global_per_day=0))
    app.dependency_overrides[_llm_or_503] = lambda: FakeLLM(lambda m: "x")
    try:
        client = TestClient(app)
        ask = {"question": "cadence norms?"}
        first = client.post("/ask", json=ask, headers={"CF-Connecting-IP": "198.51.100.4"})
        again = client.post("/ask", json=ask, headers={"CF-Connecting-IP": "198.51.100.4"})
        other = client.post("/ask", json=ask, headers={"CF-Connecting-IP": "198.51.100.5"})
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()
    assert first.status_code != 429 and other.status_code != 429
    assert again.status_code == 429


def test_ask_returns_429_when_limited(monkeypatch) -> None:
    from app.api.ask import _llm_or_503
    from app.main import app
    from app.rag.llm import FakeLLM

    monkeypatch.setattr(ratelimit, "_limiter", RateLimiter(per_client_per_hour=0, global_per_day=1))
    ratelimit.get_limiter().check("someone-else")  # use up the daily budget
    app.dependency_overrides[_llm_or_503] = lambda: FakeLLM(lambda m: "x")
    try:
        r = TestClient(app).post("/ask", json={"question": "cadence norms?"})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 429 and "daily" in r.json()["detail"]
