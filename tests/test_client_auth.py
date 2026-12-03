import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI, WebSocket
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from client_auth import ClientAuth, USERS_FILE, next_midnight, role_for, server_host, set_password, set_role


class ClientAuthTest(unittest.TestCase):
    def test_single_session_and_socket_revocation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            password = "local-only-password"
            set_password(root, "記録者A", password, "doctor")
            app = FastAPI()
            app.add_middleware(ClientAuth, cfg={}, directory=root)

            @app.websocket("/ws")
            async def events(ws: WebSocket):
                await ws.accept()
                await ws.receive_text()

            with TestClient(app, base_url="http://localhost") as client:
                self.assertEqual(client.get("/docs", follow_redirects=False).status_code, 401)
                origin = {"Origin": "http://localhost"}
                def login(value):
                    return client.post("/login", data={"username": "記録者A", "password": value}, headers=origin, follow_redirects=False)
                for fields in ({"password": password}, {"username": "別人", "password": password}):
                    self.assertEqual(client.post("/login", data=fields, headers=origin).status_code, 401)
                self.assertEqual(login("wrong").status_code, 401)
                self.assertEqual(login(password).status_code, 303)
                self.assertEqual(client.get("/docs").status_code, 200)
                self.assertEqual(client.post("/logout").status_code, 403)
                with self.assertRaises(WebSocketDisconnect):
                    with client.websocket_connect("ws://localhost/ws", headers={"Origin": "http://other"}):
                        pass
                with client.websocket_connect("ws://localhost/ws", headers=origin) as ws:
                    self.assertEqual(client.post("/logout", headers=origin, follow_redirects=False).status_code, 303)
                    self.assertEqual(ws.receive()["code"], 4001)
                self.assertEqual(client.get("/docs").status_code, 401)

    def test_authentication_ends_at_local_midnight(self):
        morning = datetime(2030, 12, 31, 8).timestamp()
        midnight = datetime(2031, 1, 1).timestamp()
        self.assertEqual(next_midnight(morning), midnight)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            set_password(root, "A", "pass-A", "doctor")
            app = FastAPI()
            app.add_middleware(ClientAuth, cfg={}, directory=root)
            with TestClient(app, base_url="http://localhost") as client:
                with patch("client_auth.time.time", return_value=morning):
                    response = client.post("/login", data={"username": "A", "password": "pass-A"},
                                           headers={"Origin": "http://localhost"}, follow_redirects=False)
                    self.assertEqual(response.status_code, 303)
                    expires = format_datetime(datetime.fromtimestamp(midnight, timezone.utc), usegmt=True)
                    self.assertIn(expires, response.headers["set-cookie"])
                    cookie = response.cookies["speech_session"]
                headers = {"Cookie": "speech_session=" + cookie}
                with patch("client_auth.time.time", return_value=midnight - 1):
                    self.assertEqual(client.get("/docs", headers=headers).status_code, 200)
                with patch("client_auth.time.time", return_value=midnight):
                    self.assertEqual(client.get("/docs", headers=headers).status_code, 401)

    def test_active_socket_closes_at_expiry(self):
        import time

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            set_password(root, "A", "pass-A", "doctor")
            app = FastAPI()
            app.add_middleware(ClientAuth, cfg={}, directory=root)

            @app.websocket("/ws")
            async def events(ws: WebSocket):
                await ws.accept()
                await ws.receive_text()

            with TestClient(app, base_url="http://localhost") as client:
                origin = {"Origin": "http://localhost"}
                with patch("client_auth.next_midnight", return_value=time.time() + 0.5):
                    response = client.post("/login", data={"username": "A", "password": "pass-A"},
                                           headers=origin, follow_redirects=False)
                # Send the issued token explicitly, even if the cookie rounded to this second.
                headers = {**origin, "Cookie": response.headers["set-cookie"].split(";", 1)[0]}
                with client.websocket_connect("ws://localhost/ws", headers=headers) as ws:
                    self.assertEqual(ws.receive()["code"], 4001)

    def test_viewer_access_and_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            set_password(root, "reader", "reader-password")
            app = FastAPI()
            app.add_middleware(ClientAuth, cfg={}, directory=root)

            @app.get("/api/session/{name}")
            def record(name: str):
                return {"name": name}

            with TestClient(app, base_url="http://localhost") as client:
                origin = {"Origin": "http://localhost"}
                client.post("/login", headers=origin,
                            data={"username": "reader", "password": "reader-password"})
                self.assertEqual(client.get("/api/session/sample").status_code, 200)
                self.assertEqual(client.post("/api/llm/soap", headers=origin).status_code, 403)
                self.assertEqual(client.get("/analysis-tools/").status_code, 403)
                with self.assertRaises(WebSocketDisconnect):
                    with client.websocket_connect("ws://localhost/ws", headers=origin):
                        pass
                with sqlite3.connect(root / USERS_FILE) as db:
                    entries = db.execute("SELECT target,status FROM audit WHERE username='reader'").fetchall()
                db.close()
                self.assertIn(("/api/session/sample", 200), entries)
                self.assertIn(("/api/llm/soap", 403), entries)

    def test_existing_account_defaults_to_viewer_and_role_change_preserves_password(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            set_password(root, "existing", "initial-password")
            path = root / USERS_FILE
            with sqlite3.connect(path) as db:
                db.execute("DROP TABLE user_roles")
            db.close()
            app = FastAPI()
            app.add_middleware(ClientAuth, cfg={}, directory=root)
            with TestClient(app, base_url="http://localhost") as client:
                origin = {"Origin": "http://localhost"}
                result = client.post("/login", headers=origin, follow_redirects=False,
                                     data={"username": "existing", "password": "initial-password"})
                self.assertEqual(result.status_code, 303)
                self.assertEqual(role_for(path, "existing"), "viewer")
                self.assertEqual(client.get("/docs").status_code, 403)
                set_role(root, "existing", "doctor")
                self.assertEqual(client.get("/docs").status_code, 200)
                set_role(root, "existing", "viewer")
                self.assertEqual(client.get("/docs").status_code, 403)

    def test_totp_enrollment_login_replay_and_recovery(self):
        import base64
        from client_auth import configure_totp, matching_step

        # RFC 6238 Appendix B SHA-1 vectors truncated to six digits.
        secret = base64.b32encode(b"12345678901234567890").decode()
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            set_password(directory, "alice", "test-password", "doctor")
            app = FastAPI()
            app.add_middleware(ClientAuth, cfg={}, directory=directory)
            with TestClient(app, base_url="http://localhost") as client:
                def login(code="", password="test-password"):
                    return client.post("/login", data={"username": "alice", "password": password, "otp": code},
                                       headers={"Origin": "http://localhost"}, follow_redirects=False)
                initial = login()
                old_cookie = initial.headers["set-cookie"].split(";", 1)[0]
                with patch("client_auth.time.time", return_value=59):
                    with self.assertRaises(ValueError):
                        configure_totp(directory, "alice", secret, "bad")
                    configure_totp(directory, "alice", secret, "287082")
                    self.assertIsNone(matching_step(secret, "287082", 1))
                with patch("client_auth.time.time", return_value=1111111109):
                    self.assertEqual(client.get("/docs", headers={"Cookie": old_cookie}).status_code, 401)
                    import re
                    self.assertNotIn('name="otp"', client.get("/login").text)
                    self.assertEqual(login(password="wrong").status_code, 401)
                    prompt = login()
                    self.assertEqual(prompt.status_code, 200)
                    self.assertNotIn("set-cookie", prompt.headers)
                    challenge = re.search(r'name="challenge" value="([^"]+)"', prompt.text)[1]
                    def submit(code):
                        return client.post("/login/otp", data={"challenge": challenge, "otp": code},
                                           headers={"Origin": "http://localhost"}, follow_redirects=False)
                    self.assertEqual(submit("287082").status_code, 401)
                    logged_in = submit("081804")
                    self.assertEqual(logged_in.status_code, 303)
                    from client_auth import authenticate
                    self.assertIsNone(authenticate(directory / USERS_FILE, "alice", "test-password", "081804"))
                headers = {"Origin": "http://localhost", "Cookie": logged_in.headers["set-cookie"].split(";", 1)[0]}
                with patch("client_auth.time.time", return_value=1111111111):
                    self.assertTrue(client.get("/account/me", headers=headers).json()["totp_enabled"])
                    fields = {"password": "test-password", "otp": "081804"}
                    # Allow the next reauthentication after the login attempts above.
                    with patch("client_auth.time.monotonic", return_value=1000000000):
                        self.assertEqual(client.post("/account/totp", headers=headers, data=fields).status_code, 403)
                        fields["otp"] = "050471"
                        self.assertEqual(client.post("/account/totp", headers=headers, data=fields).status_code, 200)
                    self.assertEqual(client.get("/account/me", headers=headers).status_code, 401)
                self.assertIsNotNone(authenticate(directory / USERS_FILE, "alice", "test-password", ""))

    def test_browser_enrollment_for_viewer(self):
        import base64
        secret = base64.b32encode(b"12345678901234567890").decode()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            set_password(root, "alice", "test-password")
            app = FastAPI()
            app.add_middleware(ClientAuth, cfg={}, directory=root)
            with TestClient(app, base_url="http://localhost") as client:
                origin = {"Origin": "http://localhost"}
                client.post("/login", data={"username": "alice", "password": "test-password"}, headers=origin)
                url = "/account/totp"
                self.assertNotIn("data:image/png", client.get(url).text)
                self.assertEqual(client.post(url, data={"password": "wrong"}, headers=origin).status_code, 403)
                with patch("client_auth.new_totp_secret", return_value=secret):
                    qr = client.post(url, data={"password": "test-password"}, headers=origin)
                self.assertIn("data:image/png;base64,iVBOR", qr.text)
                self.assertEqual(qr.headers["cache-control"], "no-store")
                with patch("client_auth.time.time", return_value=59):
                    result = client.post(url, data={"code": "287082"}, headers=origin)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(client.get(url).status_code, 401)
                from client_auth import totp_state
                self.assertTrue(totp_state(root / USERS_FILE, "alice")[0])

    def test_self_service_password_preserves_role_and_revokes_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            set_password(root, "医師A", "before", "doctor")
            app = FastAPI()
            app.add_middleware(ClientAuth, cfg={}, directory=root)
            with TestClient(app, base_url="http://localhost") as client:
                origin = {"Origin": "http://localhost"}

                def login(password):
                    return client.post("/login", data={"username": "医師A", "password": password},
                                       headers=origin, follow_redirects=False)

                self.assertEqual(login("before").status_code, 303)
                self.assertEqual(client.get("/account/me").json(),
                                 {"username": "医師A", "role": "doctor", "totp_enabled": False})
                fields = {"password": "incorrect", "new_password": "after"}
                self.assertEqual(client.post("/account/password", data=fields, headers=origin).status_code, 403)
                fields["password"] = "before"
                self.assertEqual(client.post("/account/password", data=fields, headers=origin).status_code, 200)
                self.assertEqual(client.get("/account/me").status_code, 401)
                self.assertEqual(login("before").status_code, 401)
                self.assertEqual(login("after").status_code, 303)
                self.assertEqual(client.get("/account/me").json()["role"], "doctor")

    def test_remote_bind_requires_tls(self):
        self.assertEqual(server_host({}), "127.0.0.1")
        with self.assertRaises(ValueError):
            server_host({"host": "0.0.0.0"})
