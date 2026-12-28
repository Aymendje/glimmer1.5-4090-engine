#!/usr/bin/env python3
"""Tests for glimmer_stream_client.py against a small local WebSocket server. Needs `openssl`."""
import io
import json
import os
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import glimmer_stream_client as client


def serve(tls=None):
    """Answer every frame with its opcode and length. Returns the port and the binary frames received."""
    listener = socket.create_server(("127.0.0.1", 0))
    received = []

    def handle(sock, f):
        while f.readline() not in (b"\r\n", b""):
            pass
        sock.sendall(b"HTTP/1.1 101 Switching Protocols\r\n\r\n")
        while True:
            b0, b1 = f.read(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack("!H", f.read(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", f.read(8))[0]
            mask = f.read(4)
            payload = client.apply_mask(f.read(n), mask)
            opcode = b0 & 0x0F
            if opcode == 0x8:
                return
            if opcode == 0x2:
                received.append(payload)
            reply = json.dumps({"opcode": opcode, "len": n}).encode()
            sock.sendall(bytes([0x81, len(reply)]) + reply)

    def run():
        while True:
            sock, _ = listener.accept()
            try:
                if tls:
                    sock = tls.wrap_socket(sock, server_side=True)
                with sock.makefile("rb") as f:
                    handle(sock, f)
            except (OSError, ValueError):
                pass  # the client refused the certificate or went away
            finally:
                sock.close()

    threading.Thread(target=run, daemon=True).start()
    return listener.getsockname()[1], received


class StreamClientTest(unittest.TestCase):
    def exchange(self, url, received):
        ws = client.WsClient(url)
        replies = []
        reader = threading.Thread(target=lambda: replies.extend(ws.recv_json() for _ in range(21)), daemon=True)
        reader.start()
        time.sleep(0.2)  # the reader is now waiting; sending must still work
        frames = [os.urandom(300_000) for _ in range(20)]
        ws.send_json({"type": "ping"})
        for frame in frames:
            ws.send_binary(frame)
        reader.join(20)
        self.assertFalse(reader.is_alive(), "sending or receiving hung")
        self.assertEqual([r["len"] for r in replies[1:]], [300_000] * 20)
        self.assertEqual(received, frames)
        ws.close()

    def test_mask_matches_the_definition(self):
        for n in (0, 1, 3, 4, 5, 1000):
            payload, mask = os.urandom(n), os.urandom(4)
            self.assertEqual(client.apply_mask(payload, mask), bytes(b ^ mask[i & 3] for i, b in enumerate(payload)))

    def test_plain_connection(self):
        port, received = serve()
        self.exchange(f"ws://127.0.0.1:{port}/v1", received)

    def test_tls_connection_checks_the_certificate(self):
        with tempfile.TemporaryDirectory() as d:
            cert, key = os.path.join(d, "cert.pem"), os.path.join(d, "key.pem")
            subprocess.run(
                ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=localhost",
                 "-addext", "subjectAltName=DNS:localhost", "-keyout", key, "-out", cert],
                check=True,
                capture_output=True,
            )
            tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls.load_cert_chain(cert, key)
            port, received = serve(tls)
            with self.assertRaises(ssl.SSLCertVerificationError):
                client.WsClient(f"wss://localhost:{port}/v1")
            with mock.patch.dict(os.environ, SSL_CERT_FILE=cert):
                self.exchange(f"wss://localhost:{port}/v1", received)

    def test_other_schemes_are_refused(self):
        with self.assertRaises(ValueError):
            client.WsClient("http://localhost/v1")

    def test_rtsp_option_is_only_used_for_rtsp(self):
        for source, expected in (("clip.mp4", False), ("rtsp://cam/stream", True), ("RTSPS://cam/stream", True)):
            with mock.patch.object(client.subprocess, "Popen") as popen:
                popen.return_value.stdout = io.BytesIO(b"")
                list(client.iter_ffmpeg_jpegs(source, 1.0))
            self.assertEqual("-rtsp_transport" in popen.call_args.args[0], expected, source)


if __name__ == "__main__":
    unittest.main()
