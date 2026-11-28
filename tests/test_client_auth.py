import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI, WebSocket
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from client_auth import ClientAuth, server_host, set_password


class ClientAuthTest(unittest.TestCase):
    def test_single_session_and_socket_revocation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            password = "local-only-password"
            set_password(root, password)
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
                    return client.post("/login", data={"password": value}, headers=origin, follow_redirects=False)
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

    def test_remote_bind_requires_tls(self):
        self.assertEqual(server_host({}), "127.0.0.1")
        with self.assertRaises(ValueError):
            server_host({"host": "0.0.0.0"})
