"""
Evo Trading Hub API - Authentication & Security Router
Provides loopback key auto-discovery, verification, and key regeneration.
"""

from typing import Any, Dict, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from api.context import pipeline

router = APIRouter(prefix="/api/auth", tags=["Authentication & Security"])


@router.get("/token")
def get_auth_token(request: Request) -> Dict[str, Any]:
    """
    Returns active API key only to local loopback clients (localhost / 127.0.0.1 / ::1 / testclient).
    Remote network clients receive 403 Forbidden to prevent secret exfiltration.
    """
    client_ip = request.client.host if request.client else ""
    if client_ip in ("127.0.0.1", "::1", "localhost", "testclient"):
        return {"success": True, "api_key": pipeline.get_api_key(), "is_local": True}
    return JSONResponse(
        status_code=403,
        content={
            "success": False,
            "error": "Forbidden",
            "detail": "API key auto-discovery is restricted to loopback connections (localhost). Please configure API key manually.",
        },
    )


@router.post("/verify")
def verify_auth_token(request: Request, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Verifies whether an API key is valid."""
    key = request.headers.get("X-API-Key")
    if not key:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            key = auth_header[7:].strip()
    if not key and payload and isinstance(payload, dict):
        key = payload.get("api_key")
    if not key:
        key = request.query_params.get("api_key")

    is_valid = pipeline.verify_api_key(key)
    return {"success": is_valid, "valid": is_valid}


@router.post("/regenerate-key")
def regenerate_auth_key() -> Dict[str, Any]:
    """Regenerates the system API key (protected by existing key through auth middleware)."""
    new_key = pipeline.regenerate_api_key()
    return {"success": True, "api_key": new_key, "message": "API key successfully regenerated."}
