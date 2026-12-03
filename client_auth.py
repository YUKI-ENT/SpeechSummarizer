"""Named-user browser authentication for the clinical server."""
import asyncio
import base64
import io
import qrcode
from qrcode.image.pure import PyPNGImage
from urllib.parse import quote, urlencode
import os
import hashlib
import hmac
import ipaddress
import argparse
import getpass as os_user
import re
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

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.twofactor.hotp import HOTP

from starlette.requests import HTTPConnection, Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse

USERS_FILE = ".client-users.sqlite3"
current_recorder = ContextVar("current_recorder", default=None)
AUTH_LAYOUT = """<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} | SpeechSummarizer</title>
  <style nonce="{nonce}">
    :root {{ color-scheme: dark; font-family: system-ui, "Hiragino Kaku Gothic ProN", Meiryo, sans-serif; }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; min-height: 100vh; min-height: 100svh; display: grid; place-items: center;
      padding: 24px 16px; color: #f1f6ff; background-color: #090f20;
      background-image: radial-gradient(ellipse at 16% 16%, #213f62, transparent 56%),
                        radial-gradient(ellipse at 94% 88%, #302846, transparent 54%);
    }}
    main {{
      width: min(100%, 420px); padding: clamp(24px, 6vw, 42px);
      border: 1px solid #384961; border-radius: 22px; background: #121e32;
      box-shadow: 0 24px 70px #04091380;
    }}
    .brand {{ display: flex; gap: 9px; align-items: center; color: #b1dfff; font-weight: 650; }}
    .wave {{ display: inline-flex; gap: 3px; align-items: center; height: 24px; }}
    .wave i {{ width: 3px; height: 9px; border-radius: 4px; background: currentColor; }}
    .wave i:nth-child(2) {{ height: 18px; }}
    .wave i:nth-child(3) {{ height: 24px; }}
    .wave i:nth-child(4) {{ height: 14px; }}
    h1 {{ margin: 28px 0 22px; font-size: 1.8rem; line-height: 1.3; }}
    form, label {{ display: grid; gap: 18px; }}
    label {{ gap: 8px; font-size: .9rem; font-weight: 600; color: #d9e4f1; }}
    input, button {{ width: 100%; min-height: 46px; border-radius: 10px; font: inherit; }}
    input {{ padding: 9px 12px; border: 1px solid #586a82; background: #0c1627; color: #fff; font-size: 1rem; }}
    button {{ border: 0; background: #9edaff; color: #102238; font-weight: 700; cursor: pointer; }}
    button:hover {{ background: #b6e4ff; }}
    :is(input, button, a):focus-visible {{ outline: 3px solid #8cd6ff; outline-offset: 3px; }}
    .error {{ margin: 0; border-left: 3px solid #ffa9a2; padding: 10px 12px;
             border-radius: 4px; background: #40282f; color: #ffe2de; font-size: .9rem; }}
    footer {{ margin-top: 24px; padding-top: 16px; border-top: 1px solid #33435a;
             color: #b6c4d6; font-size: .8rem; }}
    .hint {{ color: #b6c4d6; font-size: .9rem; line-height: 1.65; }}
    label small {{ color: #b6c4d6; font-weight: 400; }}
    .qr {{ display: block; max-width: 100%; height: auto; margin: 20px auto; border-radius: 8px; }}
    .success {{ padding: 14px; border-radius: 8px; background: #153837; color: #c5f5df; line-height: 1.6; }}
    footer a {{ color: #b1dfff; font-size: .9rem; text-underline-offset: 4px; }}
  </style>
</head>
<body>
  <main>
    <div class="brand">
      <span class="wave" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>
      SpeechSummarizer
    </div>
    <h1>{title}</h1>
    {content}
    <footer>{footer}</footer>
  </main>
</body>
</html>"""


LOGIN_FORM = """<form method="post" action="/login">
      <!-- login-message -->
      <label>ユーザー名<input name="username" autocomplete="username" required autofocus></label>
      <label>パスワード<input name="password" type="password" autocomplete="current-password" required></label>
      <button type="submit">ログイン</button>
    </form>"""


OTP_FORM = """<form method="post" action="/login/otp">
      <!-- login-message -->
      <input type="hidden" name="challenge" value="{challenge}">
      <label>認証アプリの6桁コード<input name="otp" inputmode="numeric" autocomplete="one-time-code" pattern="[0-9]{6}" maxlength="6" required autofocus></label>
      <button type="submit">ログイン</button>
    </form>"""


def login_page(message="", status_code=200, challenge=None):
    form = OTP_FORM.replace("{challenge}", challenge) if challenge else LOGIN_FORM
    alert = f'<p class="error" role="alert">{escape(message)}</p>' if message else ""
    return HTMLResponse(AUTH_LAYOUT.format(title="二要素認証" if challenge else "ログイン", nonce=secrets.token_urlsafe(16),
                                           content=form.replace("<!-- login-message -->", alert),
                                           footer="認証は当日限りです（サーバー時刻の午前0時まで）。"), status_code)


def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64*1024**2)


def next_midnight(now):
    tomorrow = datetime.fromtimestamp(now).date() + timedelta(days=1)
    return datetime.combine(tomorrow, day_time.min).timestamp()


VIEW_ROUTES = re.compile(
    r"/(?:|memo|static/(?:viewer\.js|account\.js|style\.css)|api/(?:sessions(?:/basic)?|patient/[^/]+/sessions|session/[^/]+|"
    r"llm/history(?:/item/[^/]+)?|memos(?:/[^/]+)?))"
)
ROLES = {"viewer", "doctor"}


def role_for(path, username):
    with closing(sqlite3.connect(path)) as db:
        row = db.execute("SELECT role FROM user_roles WHERE username=?", (username,)).fetchone()
    return row[0] if row else "viewer"


def prepare_roles(db):
    db.execute("""CREATE TABLE IF NOT EXISTS totp (
        username TEXT PRIMARY KEY, secret BLOB, last_step INTEGER NOT NULL,
        revision INTEGER NOT NULL)""")
    db.execute("CREATE TABLE IF NOT EXISTS user_roles (username TEXT PRIMARY KEY, role TEXT NOT NULL)")


def write_event(db, username, operation, target, status):
    db.execute("""CREATE TABLE IF NOT EXISTS audit (
        at TEXT, username TEXT, operation TEXT, target TEXT, status INTEGER)""")
    db.execute("INSERT INTO audit VALUES (?, ?, ?, ?, ?)",
               (datetime.now(timezone.utc).isoformat(), username, operation, target, status))


def audit(path, username, operation, target, status):
    with closing(sqlite3.connect(path)) as db, db:
        write_event(db, username, operation, target, status)


def list_user_roles(directory):
    path = directory / USERS_FILE
    if not path.is_file():
        return {}
    with closing(sqlite3.connect(path)) as db, db:
        prepare_roles(db)
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='users'").fetchone():
            return {}
        return dict(db.execute("""
            SELECT u.username, COALESCE(r.role, 'viewer')
            FROM users u LEFT JOIN user_roles r ON r.username = u.username
            ORDER BY u.username
        """))


def recent_audit(directory):
    path = directory / USERS_FILE
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='audit'").fetchone():
            return []
        return db.execute("SELECT at,username,operation,target,status FROM audit ORDER BY rowid DESC LIMIT 500").fetchall()


def set_role(directory, username, role):
    if role not in ROLES or not (directory / USERS_FILE).is_file():
        raise ValueError("登録済みユーザーと有効な権限を指定してください")
    with closing(sqlite3.connect(directory / USERS_FILE)) as db, db:
        prepare_roles(db)
        if not db.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            raise ValueError("未登録のユーザーです")
        db.execute("INSERT OR REPLACE INTO user_roles VALUES (?, ?)", (username, role))
        write_event(db, os_user.getuser(), "set_role", f"{username} {role}", 200)


def set_password(directory, username, password, role="viewer", *, create_only=False, actor=None):
    if role is not None and role not in ROLES:
        raise ValueError("権限は viewer または doctor を指定してください")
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
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, salt BLOB, digest BLOB)")
        prepare_roles(db)
        exists = db.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone()
        if create_only and exists:
            raise ValueError("このユーザー名は登録済みです")
        if role is None:
            if not exists:
                raise ValueError("未登録のユーザーです")
            row = db.execute("SELECT role FROM user_roles WHERE username=?", (username,)).fetchone()
            role = row[0] if row else "viewer"
        db.execute("INSERT OR REPLACE INTO user_roles VALUES (?, ?)", (username, role))
        db.execute("INSERT OR REPLACE INTO users VALUES (?, ?, ?)", (username, salt, hashed))
        write_event(db, actor or os_user.getuser(), "set_account", f"{username} {role}", 200)


def new_totp_secret():
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii")


def enrollment_qr(username, secret):
    label = "SpeechSummarizer:" + quote(username, safe="")
    query = urlencode({"secret": secret, "issuer": "SpeechSummarizer"})
    qr = qrcode.make(f"otpauth://totp/{label}?{query}", image_factory=PyPNGImage, box_size=4)
    output = io.BytesIO()
    qr.save(output)
    return base64.b64encode(output.getvalue()).decode("ascii")


def totp_cipher(directory, create=False):
    key_path = directory / ".client-totp.key"
    if create:
        try:
            fd = os.open(key_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "wb") as stream:
                stream.write(Fernet.generate_key())
    return Fernet(key_path.read_bytes())


def matching_step(secret, code, last_step):
    if not re.fullmatch(r"[0-9]{6}", code):
        return None
    generator = HOTP(base64.b32decode(secret), 6, hashes.SHA1())
    now = int(time.time()) // 30
    for step in (now, now - 1, now + 1):
        if step > last_step and hmac.compare_digest(generator.generate(step), code.encode("ascii")):
            return step
    return None


def totp_state(path, username):
    with closing(sqlite3.connect(path)) as db:
        row = db.execute("SELECT secret IS NOT NULL, revision FROM totp WHERE username=?", (username,)).fetchone()
    return row or (False, 0)


def configure_totp(directory, username, secret=None, code="", *, actor=None):
    path = directory / USERS_FILE
    if not path.is_file():
        raise ValueError("未登録のユーザーです")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        prepare_roles(db)
        if not db.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            raise ValueError("未登録のユーザーです")
        row = db.execute("SELECT secret IS NOT NULL, revision FROM totp WHERE username=?", (username,)).fetchone()
        enabled, revision = row or (False, 0)
        encrypted, step = None, -1
        if secret is not None:
            if enabled:
                raise ValueError("登録済みです。再登録するには先に解除してください")
            step = matching_step(secret, code, -1)
            if step is None:
                raise ValueError("コードを確認できません。時刻と入力を確認してください")
            existing_secrets = db.execute("SELECT 1 FROM totp WHERE secret IS NOT NULL LIMIT 1").fetchone()
            encrypted = totp_cipher(directory, create=not existing_secrets).encrypt(secret.encode("ascii"))
        elif not enabled:
            raise ValueError("二要素認証は登録されていません")
        db.execute("INSERT OR REPLACE INTO totp VALUES (?, ?, ?, ?)", (username, encrypted, step, revision + 1))
        write_event(db, actor or os_user.getuser(), "totp_enable" if encrypted else "totp_disable", username, 200)


def authenticate(path, username, password, code, *, begin_login=False, proof=None):
    if not path.is_file() or len(password.encode()) > 256:
        return None
    with closing(sqlite3.connect(path)) as db, db:
        query = "SELECT salt, digest FROM users WHERE username=?"
        row = db.execute(query, (username,)).fetchone()
        salt, expected = row or (bytes(16), bytes(64))
        if proof is not None:
            if row != proof[0]:
                return None
        elif not hmac.compare_digest(digest(password, salt), expected) or row is None:
            return None
        db.execute("BEGIN IMMEDIATE")
        if db.execute(query, (username,)).fetchone() != row:
            return None
        factor = db.execute("SELECT secret,last_step,revision FROM totp WHERE username=?", (username,)).fetchone()
        encrypted, last_step, revision = factor or (None, -1, 0)
        if proof is not None and (encrypted is None or revision != proof[1]):
            return None
        if encrypted is not None:
            if begin_login:
                return row, revision
            secret = totp_cipher(path.parent).decrypt(encrypted)
            step = matching_step(secret, code, last_step)
            if step is None:
                return None
            db.execute("UPDATE totp SET last_step=? WHERE username=?", (step, username))
        return revision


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
        with closing(sqlite3.connect(self.path)) as db, db:
            prepare_roles(db)
        self.username = None
        self.token = ""
        self.expires = 0
        self.revoked = asyncio.Event()
        self.challenges = {}
        self.attempts = deque()
        self.pending_factor = None

    def revoke(self):
        self.pending_factor = None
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
        if scope["path"] == "/login/otp":
            token = fields.get("challenge", [""])[0]
            entry = self.challenges.pop(token, None)
            if entry is None or entry[0] <= now:
                return login_page("ユーザー名とパスワードをもう一度入力してください", 401)
            _, username, proof = entry
            revision = await asyncio.to_thread(authenticate, self.path, username, "", fields.get("otp", [""])[0], proof=proof)
            if revision is None:
                audit(self.path, username, "login", "", 401)
                self.challenges[token] = entry
                return login_page("認証コードを確認してください", 401, token)
        else:
            revision = await asyncio.to_thread(authenticate, self.path, username, password, "", begin_login=True)
            if revision is None:
                audit(self.path, username, "login", "", 401)
                return login_page("ユーザー名とパスワードを確認してください", 401)
            if isinstance(revision, tuple):
                self.challenges = {k: v for k, v in self.challenges.items() if v[0] > now}
                token = secrets.token_urlsafe(32)
                self.challenges[token] = (now + 300, username, revision)
                return login_page(challenge=token)
        self.revoke()
        self.revoked = asyncio.Event()
        audit(self.path, username, "login", "", 303)
        self.token = secrets.token_urlsafe(32)
        self.revision = revision
        self.username = username
        self.expires = next_midnight(time.time())
        response = RedirectResponse("/", 303)
        response.set_cookie(self.name, self.token, expires=datetime.fromtimestamp(self.expires, timezone.utc), secure=self.secure,
                            httponly=True, samesite="strict")
        return response

    async def account_settings(self, scope, receive, user):
        password_change = scope["path"] == "/account/password"
        title = "パスワード変更" if password_change else "二要素認証"
        enabled = totp_state(self.path, user)[0]

        def page(content, status=200, *, complete=False):
            nonce = secrets.token_urlsafe(16)
            footer = '<a href="/">診療画面へ戻る</a>'
            if complete or status == 401:
                footer = '<a href="/login">ログイン画面へ</a>'
            elif status >= 400:
                footer = f'<a href="{scope["path"]}">入力画面に戻る</a>'
            if complete:
                content = f'<p class="success" role="status">{content}</p>'
            elif status >= 400:
                content = f'<p class="error" role="alert">{content}</p>'
            html = AUTH_LAYOUT.format(title=title, nonce=nonce, content=content, footer=footer)
            policy = (f"default-src 'none'; style-src 'nonce-{nonce}'; img-src data:; "
                      "form-action 'self'; frame-ancestors 'none'")
            return HTMLResponse(html, status, headers={"Content-Security-Policy": policy})

        if scope["method"] == "GET":
            fields = ('<label>現在のパスワード <input type="password" name="password" '
                      'autocomplete="current-password" required></label>')
            if enabled:
                fields += ('<label>現在の認証コード <input name="otp" pattern="[0-9]{6}" '
                           'inputmode="numeric" autocomplete="one-time-code" required></label>')
            if password_change:
                fields += ('<label>新しいパスワード <input type="password" name="new_password" '
                           'autocomplete="new-password" minlength="4" required><small>4文字以上で入力してください。</small></label>')
            action = title if password_change else ("二要素認証を無効化" if enabled else "登録用QRコードを表示")
            note = ""
            if not password_change:
                state = "有効" if enabled else "無効"
                note = f'<p class="hint">二要素認証は現在{state}です。</p>'
            return page(f'{note}<form method="post">{fields}<button>{action}</button></form>')
        token = self.token
        body = bytearray()
        async for chunk in Request(scope, receive).stream():
            if len(body) + len(chunk) > 4096:
                return page("入力が長すぎます", 413)
            body.extend(chunk)
        fields = parse_qs(body.decode(errors="replace"))
        if token != self.token or time.time() >= self.expires:
            return page("ログインし直してください", 401)
        if password_change or enabled or "password" in fields:
            now = time.monotonic()
            while self.attempts and now - self.attempts[0] >= 60:
                self.attempts.popleft()
            if len(self.attempts) >= 5:
                return page("1分後に再試行してください", 429)
            self.attempts.append(now)
            revision = await asyncio.to_thread(authenticate, self.path, user, fields.get("password", [""])[0],
                                               fields.get("otp", [""])[0])
            if revision is None or token != self.token or revision != self.revision:
                return page("本人確認に失敗しました", 403)
            if password_change or enabled:
                try:
                    if password_change:
                        set_password(self.path.parent, user, fields.get("new_password", [""])[0], role=None,
                                     actor=user)
                    else:
                        configure_totp(self.path.parent, user, actor=user)
                except ValueError as exc:
                    return page(escape(str(exc)), 400)
                self.revoke()
                return page("変更しました。再ログインしてください。", complete=True)
            secret = new_totp_secret()
            self.pending_factor = (secret, time.monotonic() + 300)
            qr = enrollment_qr(user, secret)
            return page('<p class="hint">認証アプリでQRコードを読み取り、5分以内に6桁の確認コードを入力してください。</p>'
                        f'<img class="qr" alt="登録用QRコード" src="data:image/png;base64,{qr}">'
                        '<form method="post"><label>確認コード <input name="code" pattern="[0-9]{6}" '
                        'inputmode="numeric" autocomplete="one-time-code" maxlength="6" required></label><button>有効化</button></form>')
        pending, self.pending_factor = self.pending_factor, None
        if not pending or time.monotonic() >= pending[1]:
            return page("登録を最初からやり直してください", 400)
        try:
            configure_totp(self.path.parent, user, pending[0], fields.get("code", [""])[0], actor=user)
        except ValueError as exc:
            return page(escape(str(exc)) + "。登録を最初からやり直してください。", 400)
        self.revoke()
        return page("登録しました。次に表示されるコードで再ログインしてください。", complete=True)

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
        if valid and totp_state(self.path, self.username)[1] != self.revision:
            self.revoke()
            valid = False
        user = self.username if valid else None
        role = role_for(self.path, user) if valid else None
        path = scope["path"]
        if ws:
            permitted = valid and trusted and origin_ok and role == "doctor"
            audit(self.path, user, "websocket", path, 101 if permitted else 403)
            if permitted:
                token = current_recorder.set(self.username)
                try:
                    async def receive_audio():
                        event = await receive()
                        if role_for(self.path, user) != "doctor" or totp_state(self.path, user)[1] != self.revision:
                            return {"type": "websocket.disconnect", "code": 1008}
                        return event
                    return await self.websocket(scope, receive_audio, send)
                finally:
                    current_recorder.reset(token)
            return await send({"type": "websocket.close", "code": 1008})
        path = scope["path"]
        if not trusted or (method not in {"GET", "HEAD", "OPTIONS"} and not origin_ok):
            response = JSONResponse({"error": "forbidden"}, 403)
        elif path in {"/login", "/login/otp"} and method == "POST":
            response = await self.login(scope, receive)
        elif path == "/login" and method == "GET":
            response = login_page()
        elif not valid:
            response = (RedirectResponse("/login", 303) if method == "GET" and
                        "text/html" in conn.headers.get("accept", "") else JSONResponse({"error": "login required"}, 401))
        elif path == "/account/me" and method == "GET":
            response = JSONResponse({"username": user, "role": role, "totp_enabled": bool(totp_state(self.path, user)[0])})
        elif path in {"/account/totp", "/account/password"} and method in {"GET", "POST"}:
            response = await self.account_settings(scope, receive, user)
        elif path == "/logout" and method == "POST":
            audit(self.path, user, "logout", "", 303)
            self.revoke()
            response = RedirectResponse("/login", 303)
            response.delete_cookie(self.name, secure=self.secure, httponly=True, samesite="strict")
        elif role != "doctor" and not (
            method in {"GET", "HEAD"} and VIEW_ROUTES.fullmatch(path)
        ):
            audit(self.path, user, method, path, 403)
            response = JSONResponse({"error": "閲覧権限ではこの操作はできません"}, 403)
        else:
            scope["clinical_role"] = role
            identifiers = scope["audit_target"] = {}
            async def private_send(message):
                if message["type"] == "http.response.start":
                    if path.startswith("/api/"):
                        target = path
                        for key in ("patient_id", "session"):
                            if key in conn.query_params:
                                target += f" {key}={conn.query_params[key][:256]}"
                        for key, value in identifiers.items():
                            target += f" {key}={value}"
                        audit(self.path, user, method, target, message["status"])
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
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--audit", action="store_true", help="直近500件の監査ログを表示")
    options.add_argument("--role", nargs=2, metavar=("USER", "ROLE"), help="既存ユーザーの権限を変更")
    options.add_argument("--totp-enable", metavar="USER", help="認証アプリを登録")
    options.add_argument("--totp-disable", metavar="USER", help="紛失時などに二要素認証を解除")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    if args.totp_enable or args.totp_disable:
        try:
            if args.totp_enable:
                secret = new_totp_secret()
                print("認証アプリに時間ベースの設定キーとして入力:", secret)
                configure_totp(directory, args.totp_enable, secret, getpass("確認用の6桁コード: "))
                print("登録しました。次のコードからログインできます。")
            elif input(f"{args.totp_disable} の二要素認証を解除しますか？ [y/N] ").lower() == "y":
                configure_totp(directory, args.totp_disable)
                print("解除しました")
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc))
        raise SystemExit()
    if args.audit:
        for event in recent_audit(directory):
            print(*event, sep="\t")
        raise SystemExit()
    if args.role:
        set_role(directory, *args.role)
        raise SystemExit()
    username = input("ユーザー名（既存ユーザーはパスワードを更新）: ")
    value = getpass("新しいパスワード（4文字以上、数字のみでも可）: ")
    if value != getpass("確認: "):
        raise SystemExit("入力が一致しません")
    role = input("権限 viewer（閲覧）/ doctor（医師） [viewer]: ").strip() or "viewer"
    set_password(Path(__file__).resolve().parent, username, value, role)
