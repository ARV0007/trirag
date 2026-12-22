"""Who may use the API, how much they may send, and what an upload really is.

Three situations:
  on your own computer   no login. Only this computer can connect, and a web page you visit can not
                         use your browser to reach it (Host and Origin are checked).
  TRIRAG_API_TOKEN set   a login for everyone, needed for Docker or another machine. A browser asks:
                         any user name, the token as the password. Scripts send it as a Bearer token.
  TRIRAG_DEMO=1          public on purpose; app.py rate-limits the expensive calls.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import ipaddress
import os
import re
from urllib.parse import urlparse

from starlette.responses import JSONResponse

OPEN = {"/api/demo-info"}                 # Docker's health check, and what the page asks first
LOCAL_NAMES = {"localhost", "127.0.0.1", "[::1]"}
MB = 1024 * 1024
MAX_BODY = 60 * MB                        # one recording + one photo + one voice note, with room


def _presented(header: str) -> str:
    scheme, _, value = header.partition(" ")
    if scheme.lower() == "bearer":
        return value.strip()
    if scheme.lower() == "basic":
        try:
            return base64.b64decode(value, validate=True).decode().partition(":")[2]
        except (binascii.Error, UnicodeDecodeError):
            return ""
    return ""


def refusal(scope) -> JSONResponse | None:
    headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
    host, origin = headers.get("host", ""), headers.get("origin")
    if origin and scope["method"] not in ("GET", "HEAD", "OPTIONS") and urlparse(origin).netloc != host:
        return JSONResponse({"detail": "cross-site request refused"}, 403)
    if scope["path"] in OPEN or os.getenv("TRIRAG_DEMO") == "1":
        return None
    token = os.getenv("TRIRAG_API_TOKEN", "")
    if token:
        if hmac.compare_digest(_presented(headers.get("authorization", "")).encode(), token.encode()):
            return None
        return JSONResponse({"detail": "log in: any user name, TRIRAG_API_TOKEN as the password"}, 401,
                            headers={"WWW-Authenticate": 'Basic realm="TriRAG"'})
    client = (scope.get("client") or ("", 0))[0]
    if client in ("127.0.0.1", "::1") and re.sub(r":\d+$", "", host) in LOCAL_NAMES:
        return None
    return JSONResponse({"detail": "set TRIRAG_API_TOKEN to use TriRAG through Docker or from another machine"}, 503)


class TooLarge(Exception):
    pass


class Gate:
    """Plain ASGI middleware: login first, then a cap on the body, counted as it arrives."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        no = refusal(scope)
        if no is not None:
            await no(scope, receive, send)
            return
        seen, too_large, started = 0, False, False

        async def capped():
            nonlocal seen, too_large
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > MAX_BODY:
                too_large = True
                raise TooLarge
            return message

        async def tracked(message):
            nonlocal started
            if too_large and not started:
                return
            started = True
            await send(message)

        try:
            await self.app(scope, capped, tracked)
        except TooLarge:
            if started:
                raise
        if too_large and not started:
            await JSONResponse({"detail": f"upload over {MAX_BODY // MB} MB"}, 413)(scope, receive, send)


# ----------------------------------------------------------------------------- uploads

def image_type(data: bytes) -> str | None:
    """What the bytes are, not what the sender called them. None if it isn't a photo we accept."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"mif1", b"hevc"):
        return "image/heic"                # what an iPhone takes
    return None


AUDIO_SUFFIXES = {".m4a", ".mp3", ".wav", ".ogg", ".oga", ".opus", ".webm", ".flac", ".aac", ".mp4", ".amr", ".3gp"}


# ----------------------------------------------------------------------------- addresses

def visitor_ip(forwarded_for: str | None, peer: str) -> str:
    """
    The visitor's address, for the demo's per-visitor limit.

    A proxy APPENDS to X-Forwarded-For, so the left end is whatever the visitor typed and a new
    made-up address there would mean a fresh allowance every time. The last public address is the
    one our own proxy saw.
    """
    for part in reversed([p.strip() for p in (forwarded_for or "").split(",")]):
        try:
            if ipaddress.ip_address(part).is_global:
                return part
        except ValueError:
            continue
    return peer
