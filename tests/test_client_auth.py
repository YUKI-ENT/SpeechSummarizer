import tempfile
import unittest
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI, WebSocket
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from client_auth import ClientAuth, next_midnight, server_host, set_password


class ClientAuthTest(unittest.TestCase):
    def test_single_session_and_socket_revocation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            password = "local-only-password"
            set_password(root, "記録者A", password)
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
            set_password(root, "A", "pass-A")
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
            set_password(root, "A", "pass-A")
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

    def test_remote_bind_requires_tls(self):
        self.assertEqual(server_host({}), "127.0.0.1")
        with self.assertRaises(ValueError):
            server_host({"host": "0.0.0.0"})
