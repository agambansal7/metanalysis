"""Regression tests for fail-closed API and upload boundaries."""

from io import BytesIO
from unittest.mock import MagicMock, patch

import fitz
import pytest
from fastapi import HTTPException, UploadFile

from app.routers.studies import _read_validated_pdf
from app.security import require_api_key


@pytest.mark.asyncio
async def test_api_auth_fails_closed_without_configured_keys():
    settings = MagicMock(app_api_keys="")
    with patch("app.security.get_settings", return_value=settings):
        with pytest.raises(HTTPException) as exc:
            await require_api_key("anything")
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_api_auth_accepts_only_configured_key():
    settings = MagicMock(app_api_keys="alpha,beta")
    with patch("app.security.get_settings", return_value=settings):
        principal = await require_api_key("beta")
        with pytest.raises(HTTPException) as exc:
            await require_api_key("wrong")
    assert principal.subject.startswith("api-key:")
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_pdf_upload_rejects_spoofed_extension():
    upload = UploadFile(filename="paper.pdf", file=BytesIO(b"not a pdf"))
    settings = MagicMock(max_upload_bytes=1024)
    with patch("app.routers.studies.get_settings", return_value=settings):
        with pytest.raises(HTTPException) as exc:
            await _read_validated_pdf(upload)
    assert exc.value.status_code == 415


@pytest.mark.asyncio
async def test_pdf_upload_validates_structure_and_returns_digest():
    document = fitz.open()
    document.new_page()
    content = document.tobytes()
    document.close()
    upload = UploadFile(
        filename="paper.pdf",
        file=BytesIO(content),
        headers={"content-type": "application/pdf"},
    )
    settings = MagicMock(max_upload_bytes=len(content) + 1)
    with patch("app.routers.studies.get_settings", return_value=settings):
        validated, digest = await _read_validated_pdf(upload)
    assert validated == content
    assert len(digest) == 64


@pytest.mark.asyncio
async def test_pdf_upload_enforces_size_limit_while_reading():
    upload = UploadFile(filename="large.pdf", file=BytesIO(b"%PDF-" + b"x" * 100))
    settings = MagicMock(max_upload_bytes=20)
    with patch("app.routers.studies.get_settings", return_value=settings):
        with pytest.raises(HTTPException) as exc:
            await _read_validated_pdf(upload)
    assert exc.value.status_code == 413
