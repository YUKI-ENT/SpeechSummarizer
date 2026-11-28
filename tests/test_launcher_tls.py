import socket
import ssl
import tempfile
import threading
import unittest
from pathlib import Path

from launcher_tls import issue_certificate


class LauncherTLSTests(unittest.TestCase):
    def test_renewal_preserves_client_trust_and_previous_server_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_cert, first_key, public_ca = issue_certificate(root, "127.0.0.1")
            trusted_ca = public_ca.read_bytes()
            old_files = (first_cert.read_bytes(), first_key.read_bytes())
            cert, key, _ = issue_certificate(root, "0.0.0.0", ["192.168.2.3", "0.0.0.0"])
            self.assertEqual(old_files, (first_cert.read_bytes(), first_key.read_bytes()))
            self.assertEqual(public_ca.read_bytes(), trusted_ca)
            self.assertEqual(list(public_ca.parent.iterdir()), [public_ca])

            server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server.load_cert_chain(cert, key)
            client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            client.load_verify_locations(cadata=trusted_ca)
            incoming, outgoing = socket.socketpair()
            with incoming, outgoing:
                incoming.settimeout(5)
                outgoing.settimeout(5)
                def serve():
                    with server.wrap_socket(incoming, server_side=True) as connection:
                        connection.sendall(b"ok")
                thread = threading.Thread(target=serve)
                thread.start()
                try:
                    with client.wrap_socket(outgoing, server_hostname="192.168.2.3") as connection:
                        self.assertEqual(connection.recv(2), b"ok")
                finally:
                    thread.join()
