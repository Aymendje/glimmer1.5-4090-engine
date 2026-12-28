#!/usr/bin/env python3
"""
Zero-dependency Push Vision Streaming CLI for glimmer1.5-4090-engine (>= v2.11.0).
Streams your macOS screen (`screencapture`), Linux screen/webcam/RTSP (`ffmpeg`),
or image snapshots directly to `ws://127.0.0.1:8080/v1/stream/vision` while letting
you ask live questions from stdin or receive proactive JSON events!

Examples:
  # Stream macOS main screen in always-active passive memory mode (0% GPU when static)
  python3 scripts/glimmer_stream_client.py --url ws://127.0.0.1:8080 --session mac-screen --source screen --mode memory --max-vision-tokens 1024

  # Stream an RTSP doorbell camera in proactive event watch mode
  python3 scripts/glimmer_stream_client.py --url ws://127.0.0.1:8080 --session front-door --source rtsp://user:pass@cam/stream --mode watch --fps 1.0
"""
import argparse
import base64
import json
import os
import select
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse


def apply_mask(payload: bytes, mask: bytes) -> bytes:
    """XOR `payload` with the repeating 4-byte mask, as one big integer (fast on whole images)."""
    n = len(payload)
    key = (mask * (n // 4 + 1))[:n]
    return (int.from_bytes(payload, "little") ^ int.from_bytes(key, "little")).to_bytes(n, "little")


class WsClient:
    def __init__(self, url: str, api_key: str = ""):
        u = urllib.parse.urlparse(url)
        if u.scheme not in ("ws", "wss") or not u.hostname:
            raise ValueError(f"expected a ws:// or wss:// address, got {url!r}")
        host = u.hostname
        port = u.port or (443 if u.scheme == "wss" else 80)
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        self.sock = socket.create_connection((host, port), timeout=30.0)
        if u.scheme == "wss":
            # Checks the server's certificate and host name.
            self.sock = ssl.create_default_context().wrap_socket(self.sock, server_hostname=host)
        self.lock = threading.Lock()
        key = base64.b64encode(os.urandom(16)).decode()
        auth_hdr = f"Authorization: Bearer {api_key}\r\n" if api_key else ""
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {f'[{host}]' if ':' in host else host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"{auth_hdr}\r\n"
        )
        self.sock.sendall(req.encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("EOF during WebSocket handshake")
            resp += chunk
        hdr, rest = resp.split(b"\r\n\r\n", 1)
        if b"101 " not in hdr.splitlines()[0]:
            raise RuntimeError(f"WebSocket handshake failed: {hdr.decode(errors='replace')}")
        self.buf = bytearray(rest)
        self.io_lock = threading.Lock()
        self.sock.setblocking(False)

    def _io(self, op, writing: bool):
        """Run one non-blocking socket call, waiting (without the lock) until it can proceed.

        One thread sends frames while another receives, and a TLS connection must not be used by two
        threads at the same moment.
        """
        while True:
            try:
                with self.io_lock:
                    return op()
            except ssl.SSLWantReadError:
                wait_to_write = False
            except ssl.SSLWantWriteError:
                wait_to_write = True
            except BlockingIOError:
                wait_to_write = writing
            select.select([] if wait_to_write else [self.sock], [self.sock] if wait_to_write else [], [], 1.0)

    def _send_all(self, data: bytes):
        rest = memoryview(data)
        while rest:
            sent = self._io(lambda: self.sock.send(rest), writing=True)
            rest = rest[sent:]

    def _recv_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self._io(lambda: self.sock.recv(65536), writing=False)
            if not chunk:
                raise EOFError("WebSocket closed")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes):
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytearray([0x80 | opcode])
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = apply_mask(payload, mask)
        with self.lock:
            self._send_all(bytes(hdr) + masked)

    def send_json(self, obj: dict):
        self._send_frame(0x1, json.dumps(obj).encode("utf-8"))

    def send_binary(self, data: bytes):
        self._send_frame(0x2, data)

    def recv_json(self) -> dict:
        while True:
            b0, b1 = self._recv_exact(2)
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            payload = self._recv_exact(length)
            if mask:
                payload = apply_mask(payload, mask)
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                raise EOFError("Server closed WebSocket")
            if opcode == 0x1:
                return json.loads(payload.decode("utf-8"))

    def close(self):
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        self.sock.close()


def capture_screen_jpeg(display: int = 1) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        path = tf.name
    try:
        subprocess.run(
            ["screencapture", "-x", "-t", "jpg", "-D", str(display), path],
            check=True,
            capture_output=True,
        )
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def iter_ffmpeg_jpegs(source: str, fps: float):
    """Yield raw JPEG frames from an RTSP/HTTP/device/file source via ffmpeg MJPEG pipe."""
    # FFmpeg refuses to start if an RTSP-only option is given for another kind of source.
    is_rtsp = source.lower().startswith(("rtsp://", "rtsps://"))
    cmd = [
        "ffmpeg",
        "-loglevel", "error",
        *(["-rtsp_transport", "tcp"] if is_rtsp else []),
        "-i", source,
        "-vf", f"fps={fps}",
        "-q:v", "4",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    buf = bytearray()
    try:
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                soi = buf.find(b"\xff\xd8")
                if soi < 0:
                    buf.clear()
                    break
                eoi = buf.find(b"\xff\xd9", soi + 2)
                if eoi < 0:
                    if soi > 0:
                        del buf[:soi]
                    break
                frame = bytes(buf[soi : eoi + 2])
                del buf[: eoi + 2]
                yield frame
    finally:
        proc.terminate()


def main():
    ap = argparse.ArgumentParser(description="Push Vision Stream client for glimmer-engine")
    ap.add_argument("--url", default="ws://127.0.0.1:8080", help="Base ws:// URL of glimmer-server")
    ap.add_argument("--session", default="live-stream", help="Session ID (e.g. front-door, mac-screen)")
    ap.add_argument("--source", default="screen", help="'screen' (macOS screencapture) or any ffmpeg/RTSP URL")
    ap.add_argument("--display", type=int, default=1, help="macOS display index for --source screen")
    ap.add_argument("--mode", choices=["watch", "memory", "on_demand"], default="watch")
    ap.add_argument("--fps", type=float, default=1.0, help="Capture push rate in FPS")
    ap.add_argument("--max-vision-tokens", type=int, default=512, help="Vision token budget (512 cam, 1024-1536 screen)")
    ap.add_argument("--change-threshold", type=float, default=0.04, help="CPU tile-diff threshold (0.0-1.0)")
    ap.add_argument("--temporal-pair", action="store_true", help="Enable 2-frame temporal motion pooling")
    ap.add_argument("--watch-prompt", default=None, help="Custom proactive watch prompt")
    ap.add_argument("--api-key", default=os.environ.get("GLIMMER_STREAM_API_KEY", ""))
    args = ap.parse_args()

    ws_url = f"{args.url.rstrip('/')}/v1/stream/vision?session_id={urllib.parse.quote(args.session)}"
    ws = WsClient(ws_url, api_key=args.api_key)
    print(f"[stream] Connected to {ws_url}", flush=True)

    cfg = {
        "type": "config",
        "mode": args.mode,
        "max_vision_tokens": args.max_vision_tokens,
        "change_threshold": args.change_threshold,
        "temporal_pair": args.temporal_pair,
        "min_interval_ms": max(100, int(1000.0 / max(args.fps, 0.1) * 0.8)),
        "keep_alive_secs": 120,
    }
    if args.watch_prompt:
        cfg["watch_prompt"] = args.watch_prompt
    ws.send_json(cfg)

    stop = threading.Event()

    def recv_loop():
        try:
            while not stop.is_set():
                msg = ws.recv_json()
                t = msg.get("type")
                if t == "query_delta":
                    sys.stdout.write(msg.get("content", ""))
                    sys.stdout.flush()
                elif t == "query_result":
                    tm = msg.get("timings", {})
                    print(
                        f"\n[query_result frames={msg.get('frames_used')} pf={tm.get('prefill_ms',0):.0f}ms "
                        f"dec={tm.get('decode_ms',0):.0f}ms cached={tm.get('cached_tokens',0)}]\n> ",
                        end="",
                        flush=True,
                    )
                elif t == "event":
                    tm = msg.get("timings", {})
                    print(
                        f"\n[EVENT #{msg.get('frame_index')} t={msg.get('ts_s')}s "
                        f"chg={msg.get('change_score')} {tm.get('total_ms',0):.0f}ms] "
                        f"{msg.get('content')}\n> ",
                        end="",
                        flush=True,
                    )
                elif t == "frame_encoded":
                    print(
                        f"[frame #{msg.get('frame_index')} {msg.get('n_tokens')}tok "
                        f"{msg.get('encode_ms')}ms chg={msg.get('change_score')} "
                        f"hist={msg.get('history_frames')}]",
                        flush=True,
                    )
                elif t in ("ready", "config_ack", "error"):
                    print(f"[{t}] {json.dumps(msg)}", flush=True)
        except EOFError:
            stop.set()

    def stdin_loop():
        print("Type a live question anytime and press Enter (Ctrl+C to stop):\n> ", end="", flush=True)
        qseq = 1
        for line in sys.stdin:
            q = line.strip()
            if not q:
                print("> ", end="", flush=True)
                continue
            ws.send_json({"type": "query", "id": f"cli-{qseq}", "prompt": q, "stream": True})
            qseq += 1

    threading.Thread(target=recv_loop, daemon=True).start()
    if sys.stdin.isatty():
        threading.Thread(target=stdin_loop, daemon=True).start()

    try:
        if args.source == "screen":
            interval = 1.0 / max(args.fps, 0.05)
            while not stop.is_set():
                t0 = time.perf_counter()
                ws.send_binary(capture_screen_jpeg(args.display))
                dt = time.perf_counter() - t0
                if dt < interval:
                    stop.wait(interval - dt)
        else:
            for jpg in iter_ffmpeg_jpegs(args.source, args.fps):
                if stop.is_set():
                    break
                ws.send_binary(jpg)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        ws.close()


if __name__ == "__main__":
    main()
