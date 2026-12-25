"""Security and observability tests."""

from fastapi.testclient import TestClient
import pytest
from fastapi import HTTPException

from app.api import main, security
from app.api.security import RateLimiter


def test_rate_limiter_allows_requests_within_limit():
    limiter = RateLimiter(max_requests=2, window_seconds=60)

    assert limiter.allow("client-a", now=100) == (True, 0)
    assert limiter.allow("client-a", now=101) == (True, 0)


def test_rate_limiter_rejects_excess_requests():
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.allow("client-a", now=100) == (True, 0)

    allowed, retry_after = limiter.allow("client-a", now=101)

    assert allowed is False
    assert retry_after > 0


def test_rate_limiter_resets_after_window():
    limiter = RateLimiter(max_requests=1, window_seconds=10)

    assert limiter.allow("client-a", now=100) == (True, 0)
    assert limiter.allow("client-a", now=111) == (True, 0)


def test_rate_limiter_is_per_client():
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.allow("client-a", now=100) == (True, 0)
    assert limiter.allow("client-b", now=100) == (True, 0)


def test_rate_limiter_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        RateLimiter(max_requests=0, window_seconds=60)

    with pytest.raises(ValueError):
        RateLimiter(max_requests=10, window_seconds=0)


def test_missing_api_key_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")

    client = TestClient(main.app)
    response = client.post(
        "/ask",
        json={"question": "Explain RAG"},
    )

    assert response.status_code == 401


def test_invalid_api_key_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "correct-secret")

    client = TestClient(main.app)
    response = client.post(
        "/ask",
        headers={"X-API-Key": "wrong-secret"},
        json={"question": "Explain RAG"},
    )

    assert response.status_code == 401


def test_missing_server_api_key_returns_503(monkeypatch):
    monkeypatch.setenv("API_KEY", "")

    client = TestClient(main.app)
    response = client.post(
        "/ask",
        headers={"X-API-Key": "some-key"},
        json={"question": "Explain RAG"},
    )

    assert response.status_code == 503


def test_valid_api_key_allows_rag_request(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")

    def fake_run_rag_graph(question, session_id):
        return {
            "answer": "Authenticated answer.",
            "sources": [],
        }

    monkeypatch.setattr(
        main,
        "run_rag_graph",
        fake_run_rag_graph,
    )

    client = TestClient(main.app)
    response = client.post(
        "/ask",
        headers={"X-API-Key": "test-secret"},
        json={"question": "Explain RAG"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Authenticated answer."


def test_root_endpoint_remains_public():
    client = TestClient(main.app)

    response = client.get("/")

    assert response.status_code == 200


def test_health_endpoint_remains_public():
    client = TestClient(main.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_request_id_is_returned():
    client = TestClient(main.app)

    response = client.get(
        "/health",
        headers={"X-Request-ID": "security-test-123"},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "security-test-123"


def test_invalid_request_id_is_replaced():
    client = TestClient(main.app)

    response = client.get(
        "/health",
        headers={"X-Request-ID": "invalid request id"},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "invalid request id"


def test_request_body_size_limit(monkeypatch):
    monkeypatch.setenv("MAX_REQUEST_BYTES", "10")

    client = TestClient(main.app)

    response = client.post(
        "/health",
        content=b"x" * 20,
        headers={"Content-Type": "application/octet-stream"},
    )

    assert response.status_code == 413


def test_question_validation_rejects_blank_question(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")

    def reject_empty_question(question, session_id):
        raise ValueError("Question cannot be empty.")

    monkeypatch.setattr(
        main,
        "run_rag_graph",
        reject_empty_question,
    )

    client = TestClient(main.app)

    response = client.post(
        "/ask",
        headers={"X-API-Key": "test-secret"},
        json={"question": "   "},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty."


def test_question_validation_rejects_too_long_question(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")

    client = TestClient(main.app)

    response = client.post(
        "/ask",
        headers={"X-API-Key": "test-secret"},
        json={"question": "x" * 4001},
    )

    assert response.status_code == 422


def test_openapi_contains_api_key_security_scheme():
    client = TestClient(main.app)

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schemas = response.json()["components"]["securitySchemes"]

    assert any(
        scheme.get("name") == "X-API-Key"
        for scheme in schemas.values()
    )
