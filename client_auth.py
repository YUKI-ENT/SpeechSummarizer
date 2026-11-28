"""Single-user browser authentication for the clinical server."""
import asyncio
import hashlib
import hmac
import ipaddress
import os
import secrets
import tempfile
import time
from collections import deque
from getpass import getpass
from pathlib import Path
from urllib.parse import parse_qs

from starlette.requests import HTTPConnection, Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse

PASSWORD_FILE = ".client-password"
LIFETIME = 8 * 60 * 60
LOGIN = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ログイン | SpeechSummarizer</title><main><h1>SpeechSummarizer</h1>
<form method="post" action="/login"><label>パスワード
<input name="password" type="password" autocomplete="current-password" required autofocus>
</label><button>ログイン</button></form>{message}</main></html>"""


def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64*1024**2)


def set_password(directory, password):
    if len(password) < 4 or len(password.encode()) > 256:
        raise ValueError("パスワードは4文字以上、UTF-8で256バイト以内にしてください")
    salt = secrets.token_bytes(16)
    record = salt.hex() + ":" + digest(password, salt).hex()
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        f.write(record.encode())
    os.replace(f.name, directory / PASSWORD_FILE)


def server_host(cfg):
    host = cfg.get("host", "127.0.0.1")
    address = ipaddress.ip_address(host) if host != "localhost" else ipaddress.ip_address("127.0.0.1")
    if not address.is_loopback and not (cfg.get("ssl") or {}).get("enabled"):
        raise ValueError("LANから接続する場合はHTTPSを有効にしてください")
    return host


class ClientAuth:
    def __init__(self, app, cfg, directory):
        self.app = app
        self.secure = bool((cfg.get("ssl") or {}).get("enabled"))
        self.local_hosts = {"localhost", "127.0.0.1", "::1", server_host(cfg)}
        self.name = "__Host-speech_session" if self.secure else "speech_session"
        self.path = directory / PASSWORD_FILE
        self.token = ""
        self.expires = 0
        self.revoked = asyncio.Event()
        self.attempts = deque()

    def revoke(self):
        self.token = ""
        self.revoked.set()

    async def login(self, scope, receive):
        now = time.monotonic()
        while self.attempts and now - self.attempts[0] >= 60:
            self.attempts.popleft()
        if len(self.attempts) >= 5:
            return HTMLResponse(LOGIN.format(message="1分後にもう一度お試しください"), 429)
        self.attempts.append(now)
        body = bytearray()
        async for chunk in Request(scope, receive).stream():
            if len(body) + len(chunk) > 4096:
                return JSONResponse({}, 413)
            body.extend(chunk)
        password = parse_qs(body.decode(errors="replace")).get("password", [""])[0]
        salt, expected = self.path.read_text().strip().split(":")
        if len(password.encode()) > 256 or not hmac.compare_digest(
            await asyncio.to_thread(digest, password, bytes.fromhex(salt)), bytes.fromhex(expected)
        ):
            return HTMLResponse(LOGIN.format(message="パスワードが違います"), 401)
        self.revoke()
        self.revoked = asyncio.Event()
        self.token = secrets.token_urlsafe(32)
        self.expires = time.monotonic() + LIFETIME
        response = RedirectResponse("/", 303)
        response.set_cookie(self.name, self.token, max_age=LIFETIME, secure=self.secure,
                            httponly=True, samesite="strict")
        return response

    async def websocket(self, scope, receive, send):
        worker = asyncio.create_task(self.app(scope, receive, send))
        revocation = asyncio.create_task(self.revoked.wait())
        try:
            done, _ = await asyncio.wait((worker, revocation), timeout=max(0, self.expires-time.monotonic()),
                                         return_when=asyncio.FIRST_COMPLETED)
            if worker in done:
                await worker
            else:
                await send({"type": "websocket.close", "code": 4001})
        finally:
            revocation.cancel()
            worker.cancel()
            await asyncio.gather(worker, revocation, return_exceptions=True)

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            return await self.app(scope, receive, send)
        conn = HTTPConnection(scope)
        ws = scope["type"] == "websocket"
        method = scope.get("method")
        scheme = "https" if self.secure else "http"
        host = conn.headers.get("host", "")
        origin_ok = conn.headers.get("origin") == f"{scheme}://{host}"
        trusted = self.secure or conn.url.hostname in self.local_hosts
        cookie = conn.cookies.get(self.name, "")
        valid = bool(self.token and time.monotonic() < self.expires and
                     hmac.compare_digest(cookie.encode(), self.token.encode()))
        if ws:
            if valid and trusted and origin_ok:
                return await self.websocket(scope, receive, send)
            return await send({"type": "websocket.close", "code": 1008})
        path = scope["path"]
        if not trusted or (method not in {"GET", "HEAD", "OPTIONS"} and not origin_ok):
            response = JSONResponse({"error": "forbidden"}, 403)
        elif path == "/login" and method == "POST":
            response = await self.login(scope, receive)
        elif path == "/login" and method == "GET":
            response = HTMLResponse(LOGIN.format(message=""))
        elif not valid:
            response = (RedirectResponse("/login", 303) if method == "GET" and
                        "text/html" in conn.headers.get("accept", "") else JSONResponse({"error": "login required"}, 401))
        elif path == "/logout" and method == "POST":
            self.revoke()
            response = RedirectResponse("/login", 303)
            response.delete_cookie(self.name, secure=self.secure, httponly=True, samesite="strict")
        else:
            async def private_send(message):
                if message["type"] == "http.response.start":
                    message["headers"] = list(message["headers"]) + [(b"cache-control", b"no-store"),
                                                                     (b"x-frame-options", b"DENY")]
                await send(message)
            return await self.app(scope, receive, private_send)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        await response(scope, receive, send)


if __name__ == "__main__":
    value = getpass("新しいパスワード: ")
    if value != getpass("確認: "):
        raise SystemExit("入力が一致しません")
    set_password(Path(__file__).resolve().parent, value)
