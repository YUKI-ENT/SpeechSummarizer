"""Named-user browser authentication for the clinical server."""
import asyncio
import hashlib
import hmac
import ipaddress
import secrets
import sqlite3
import time
from collections import deque
from contextlib import closing
from contextvars import ContextVar
from datetime import datetime, time as day_time, timedelta, timezone
from getpass import getpass
from html import escape
from pathlib import Path
from urllib.parse import parse_qs

from starlette.requests import HTTPConnection, Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse

USERS_FILE = ".client-users.sqlite3"
current_recorder = ContextVar("current_recorder", default=None)
LOGIN = """<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ログイン | SpeechSummarizer</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, "Hiragino Kaku Gothic ProN", Meiryo, sans-serif; }
    * { box-sizing: border-box; }
    body {
      margin: 0; min-height: 100vh; min-height: 100svh; display: grid; place-items: center;
      padding: 24px 16px; color: #f1f6ff; background-color: #090f20;
      background-image: radial-gradient(ellipse at 16% 16%, #213f62, transparent 56%),
                        radial-gradient(ellipse at 94% 88%, #302846, transparent 54%);
    }
    main {
      width: min(100%, 420px); padding: clamp(24px, 6vw, 42px);
      border: 1px solid #384961; border-radius: 22px; background: #121e32;
      box-shadow: 0 24px 70px #04091380;
    }
    .brand { display: flex; gap: 9px; align-items: center; color: #b1dfff; font-weight: 650; }
    .wave { display: inline-flex; gap: 3px; align-items: center; height: 24px; }
    .wave i { width: 3px; height: 9px; border-radius: 4px; background: currentColor; }
    .wave i:nth-child(2) { height: 18px; }
    .wave i:nth-child(3) { height: 24px; }
    .wave i:nth-child(4) { height: 14px; }
    h1 { margin: 28px 0 22px; font-size: 1.8rem; line-height: 1.3; }
    form, label { display: grid; gap: 18px; }
    label { gap: 8px; font-size: .9rem; font-weight: 600; color: #d9e4f1; }
    input, button { width: 100%; min-height: 46px; border-radius: 10px; font: inherit; }
    input { padding: 9px 12px; border: 1px solid #586a82; background: #0c1627; color: #fff; font-size: 1rem; }
    button { border: 0; background: #9edaff; color: #102238; font-weight: 700; cursor: pointer; }
    button:hover { background: #b6e4ff; }
    :is(input, button):focus-visible { outline: 3px solid #8cd6ff; outline-offset: 3px; }
    .error { margin: 0; border-left: 3px solid #ffa9a2; padding: 10px 12px;
             border-radius: 4px; background: #40282f; color: #ffe2de; font-size: .9rem; }
    footer { margin-top: 24px; padding-top: 16px; border-top: 1px solid #33435a;
             color: #b6c4d6; font-size: .8rem; }
  </style>
</head>
<body>
  <main>
    <div class="brand">
      <span class="wave" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>
      SpeechSummarizer
    </div>
    <h1>ログイン</h1>
    <form method="post" action="/login">
      <!-- login-message -->
      <label>ユーザー名<input name="username" autocomplete="username" required autofocus></label>
      <label>パスワード<input name="password" type="password" autocomplete="current-password" required></label>
      <button type="submit">ログイン</button>
    </form>
    <footer>認証は当日限りです（サーバー時刻の午前0時まで）。</footer>
  </main>
</body>
</html>"""


def login_page(message="", status_code=200):
    alert = f'<p class="error" role="alert">{escape(message)}</p>' if message else ""
    return HTMLResponse(LOGIN.replace("<!-- login-message -->", alert), status_code)


def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64*1024**2)


def next_midnight(now):
    tomorrow = datetime.fromtimestamp(now).date() + timedelta(days=1)
    return datetime.combine(tomorrow, day_time.min).timestamp()


def set_password(directory, username, password):
    username = username.strip()
    if not username or len(username) > 64 or not username.isprintable():
        raise ValueError("ユーザー名は印刷可能な文字で1～64文字にしてください")
    if len(password) < 4 or len(password.encode()) > 256:
        raise ValueError("パスワードは4文字以上、UTF-8で256バイト以内にしてください")
    salt = secrets.token_bytes(16)
    hashed = digest(password, salt)
    path = directory / USERS_FILE
    path.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, salt BLOB, digest BLOB)")
        db.execute("INSERT OR REPLACE INTO users VALUES (?, ?, ?)", (username, salt, hashed))


def verify_credentials(path, username, password):
    if not path.is_file() or len(password.encode()) > 256:
        return False
    with closing(sqlite3.connect(path)) as db:
        row = db.execute("SELECT salt, digest FROM users WHERE username = ?", (username,)).fetchone()
    salt, expected = row or (bytes(16), bytes(64))
    return hmac.compare_digest(digest(password, salt), expected) and row is not None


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
        self.path = directory / USERS_FILE
        self.username = None
        self.token = ""
        self.expires = 0
        self.revoked = asyncio.Event()
        self.attempts = deque()

    def revoke(self):
        self.username = None
        self.token = ""
        self.revoked.set()

    async def login(self, scope, receive):
        now = time.monotonic()
        while self.attempts and now - self.attempts[0] >= 60:
            self.attempts.popleft()
        if len(self.attempts) >= 5:
            return login_page("1分後にもう一度お試しください", 429)
        self.attempts.append(now)
        body = bytearray()
        async for chunk in Request(scope, receive).stream():
            if len(body) + len(chunk) > 4096:
                return JSONResponse({}, 413)
            body.extend(chunk)
        fields = parse_qs(body.decode(errors="replace"))
        username = fields.get("username", [""])[0].strip()
        password = fields.get("password", [""])[0]
        if not await asyncio.to_thread(verify_credentials, self.path, username, password):
            return login_page("ユーザー名またはパスワードが違います", 401)
        self.revoke()
        self.revoked = asyncio.Event()
        self.token = secrets.token_urlsafe(32)
        self.username = username
        self.expires = next_midnight(time.time())
        response = RedirectResponse("/", 303)
        response.set_cookie(self.name, self.token, expires=datetime.fromtimestamp(self.expires, timezone.utc), secure=self.secure,
                            httponly=True, samesite="strict")
        return response

    async def websocket(self, scope, receive, send):
        worker = asyncio.create_task(self.app(scope, receive, send))
        revocation = asyncio.create_task(self.revoked.wait())
        try:
            done, _ = await asyncio.wait((worker, revocation), timeout=max(0, self.expires-time.time()),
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
        valid = bool(self.token and time.time() < self.expires and
                     hmac.compare_digest(cookie.encode(), self.token.encode()))
        if ws:
            if valid and trusted and origin_ok:
                token = current_recorder.set(self.username)
                try:
                    return await self.websocket(scope, receive, send)
                finally:
                    current_recorder.reset(token)
            return await send({"type": "websocket.close", "code": 1008})
        path = scope["path"]
        if not trusted or (method not in {"GET", "HEAD", "OPTIONS"} and not origin_ok):
            response = JSONResponse({"error": "forbidden"}, 403)
        elif path == "/login" and method == "POST":
            response = await self.login(scope, receive)
        elif path == "/login" and method == "GET":
            response = login_page()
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
            token = current_recorder.set(self.username)
            try:
                return await self.app(scope, receive, private_send)
            finally:
                current_recorder.reset(token)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        await response(scope, receive, send)


if __name__ == "__main__":
    username = input("ユーザー名（既存ユーザーはパスワードを更新）: ")
    value = getpass("新しいパスワード（4文字以上、数字のみでも可）: ")
    if value != getpass("確認: "):
        raise SystemExit("入力が一致しません")
    set_password(Path(__file__).resolve().parent, username, value)
