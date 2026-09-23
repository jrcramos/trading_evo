import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import pytest
from fastapi.testclient import TestClient
from api.app import app, pipeline


@pytest.fixture(scope="module")
def client():
    # TestClient connects as local loopback ('testclient' or 127.0.0.1)
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def api_key():
    return pipeline.get_api_key()


# --- CORS Verification Tests ---

def test_cors_allowed_localhost(client):
    """Verifies that localhost:8000 is allowed by CORS with credentials."""
    response = client.options(
        "/api/status",
        headers={
            "Origin": "http://localhost:8000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.headers.get("access-control-allow-origin") == "http://localhost:8000"
    assert response.headers.get("access-control-allow-credentials") == "true"


def test_cors_allowed_127_0_0_1(client):
    """Verifies that 127.0.0.1:8000 is allowed by CORS with credentials."""
    response = client.options(
        "/api/status",
        headers={
            "Origin": "http://127.0.0.1:8000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"


def test_cors_rejected_unauthorized_origin(client):
    """Verifies that unauthorized external origins do NOT receive access-control-allow-origin."""
    response = client.options(
        "/api/status",
        headers={
            "Origin": "https://malicious-crypto-drainer.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    # When CORS rejects the origin, Access-Control-Allow-Origin header is omitted
    assert "access-control-allow-origin" not in response.headers


# --- Public Read-Only Endpoints Tests ---

def test_public_get_endpoints_do_not_require_auth(client):
    """Read-only GET endpoints must remain accessible without auth headers."""
    res_status = client.get("/api/status")
    assert res_status.status_code == 200

    res_assets = client.get("/api/assets")
    assert res_assets.status_code == 200

    res_prices = client.get("/api/live-prices")
    assert res_prices.status_code == 200


# --- Destructive / Mutating Endpoint Auth Tests ---

def test_mutating_endpoints_reject_missing_api_key(client):
    """Mutating operations must return 401 Unauthorized when no key is supplied."""
    # Settings update
    res = client.post("/api/settings", json={"capital": 5000.0})
    assert res.status_code == 401
    assert "Unauthorized" in res.text

    # Asset delete
    res = client.delete("/api/assets/NONEXISTENT_XYZ")
    assert res.status_code == 401

    # Pipeline run
    res = client.post("/api/pipeline/run/BTC")
    assert res.status_code == 401

    # Pipeline batch run
    res = client.post("/api/pipeline/run-all")
    assert res.status_code == 401

    # Job start
    res = client.post("/api/jobs/start?scenario=1&asset_id=BTC")
    assert res.status_code == 401

    # Discord dispatch
    res = client.post("/api/signals/dispatch/BTC")
    assert res.status_code == 401


def test_mutating_endpoints_reject_invalid_api_key(client):
    """Mutating operations must return 401 Unauthorized when an invalid key is supplied."""
    res = client.post(
        "/api/settings",
        json={"capital": 5000.0},
        headers={"X-API-Key": "invalid_bogus_key_12345"},
    )
    assert res.status_code == 401


def test_mutating_endpoints_accept_valid_api_key_header(client, api_key):
    """Mutating operations must succeed when valid X-API-Key is provided."""
    res = client.post(
        "/api/settings",
        json={"capital": 1000.0},
        headers={"X-API-Key": api_key},
    )
    assert res.status_code == 200
    assert res.json().get("success") is True


def test_mutating_endpoints_accept_bearer_token(client, api_key):
    """Mutating operations must succeed when valid Authorization: Bearer token is provided."""
    res = client.post(
        "/api/settings",
        json={"capital": 1000.0},
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert res.status_code == 200


def test_mutating_endpoints_accept_query_param(client, api_key):
    """Mutating operations must succeed when valid api_key query parameter is provided."""
    res = client.post(
        f"/api/settings?api_key={api_key}",
        json={"capital": 1000.0},
    )
    assert res.status_code == 200


# --- Auth Helper Endpoints Tests ---

def test_auth_token_loopback_discovery(client, api_key):
    """Local loopback clients can discover the active API key via /api/auth/token."""
    res = client.get("/api/auth/token")
    assert res.status_code == 200
    data = res.json()
    assert data.get("success") is True
    assert data.get("api_key") == api_key


def test_auth_verify_endpoint(client, api_key):
    """The /api/auth/verify endpoint correctly validates API keys."""
    # Valid key in header
    res_valid = client.post("/api/auth/verify", headers={"X-API-Key": api_key})
    assert res_valid.status_code == 200
    assert res_valid.json().get("valid") is True

    # Invalid key in body
    res_invalid = client.post("/api/auth/verify", json={"api_key": "wrong_key"})
    assert res_invalid.status_code == 200
    assert res_invalid.json().get("valid") is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
