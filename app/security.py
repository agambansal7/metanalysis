"""Small, fail-closed authentication primitives for the API."""

import hashlib
import hmac
from dataclasses import dataclass

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.config import get_settings


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True)
class Principal:
    """Pseudonymous identity derived from a configured credential."""

    subject: str


def _configured_keys() -> list[str]:
    return [key.strip() for key in get_settings().app_api_keys.split(",") if key.strip()]


async def require_api_key(api_key: str | None = Security(api_key_header)) -> Principal:
    """Authenticate API traffic without leaking whether a supplied key was close."""
    keys = _configured_keys()
    if not keys:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API access is locked until APP_API_KEYS is configured.",
        )

    if api_key is None or not any(hmac.compare_digest(api_key, key) for key in keys):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid X-API-Key header is required.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    subject = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    return Principal(subject=f"api-key:{subject}")
