"""Non-blocking reality-view broadcaster: serves viz/reality.html over HTTP and pushes scene messages to browsers over a WebSocket, standard library only (nothing extra to install on the Pi).

publish() only swaps each client's latest-message slot and returns; one sender thread per browser does the socket writes, so a slow or stalled viewer drops frames instead of slowing the control loop.
"""
import base64
import hashlib
import json
import os
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_PORT = 8765
HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reality.html")
SEND_TIMEOUT_S = 2.0            # a viewer that can't take a frame this long is dropped
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def ws_frame(payload: bytes, binary: bool = False) -> bytes:
    """One unmasked, unfragmented server-to-client WebSocket frame."""
    head = bytes([0x82 if binary else 0x81])
    n = len(payload)
    if n < 126:
        head += bytes([n])
    elif n < 1 << 16:
        head += bytes([126]) + struct.pack(">H", n)
    else:
        head += bytes([127]) + struct.pack(">Q", n)
    return head + payload


def ws_accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()


class _Client:
    """Latest-only outbox for one viewer: text scene plus an optional camera JPEG."""

    def __init__(self, sock):
        self.sock = sock
        self.cond = threading.Condition()
        self.scene: bytes | None = None
        self.jpeg: bytes | None = None
        self.closed = False

    def offer(self, scene: bytes, jpeg: bytes | None) -> None:
        with self.cond:
            self.scene = scene
            if jpeg is not None:
                self.jpeg = jpeg
            self.cond.notify()

    def run(self) -> None:
        self.sock.settimeout(SEND_TIMEOUT_S)
        try:
            while True:
                with self.cond:
                    while self.scene is None and not self.closed:
                        self.cond.wait(1.0)
                    if self.closed:
                        return
                    scene, jpeg, self.scene, self.jpeg = self.scene, self.jpeg, None, None
                if jpeg is not None:
                    self.sock.sendall(ws_frame(jpeg, binary=True))
                self.sock.sendall(ws_frame(scene))
        except OSError:
            pass
        finally:
            self.closed = True


class SceneServer:
    """HTTP + WebSocket server on one port: GET / is the viewer, GET /ws the scene stream."""

    def __init__(self, port: int = DEFAULT_PORT, host: str = "0.0.0.0", html_path: str = HTML_PATH):
        self.clients: list[_Client] = []
        self._lock = threading.Lock()
        self.html_path = html_path
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path.split("?")[0] == "/ws" and self.headers.get("Upgrade", "").lower() == "websocket":
                    return server._upgrade(self)
                if self.path.split("?")[0] not in ("/", "/index.html", "/reality.html"):
                    return self.send_error(404)
                with open(server.html_path, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]

    def start(self) -> "SceneServer":
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def _upgrade(self, handler) -> None:
        key = handler.headers.get("Sec-WebSocket-Key")
        if not key:
            return handler.send_error(400)
        handler.send_response(101, "Switching Protocols")
        handler.send_header("Upgrade", "websocket")
        handler.send_header("Connection", "Upgrade")
        handler.send_header("Sec-WebSocket-Accept", ws_accept_key(key))
        handler.end_headers()
        handler.wfile.flush()
        handler.close_connection = True
        client = _Client(handler.connection)
        with self._lock:
            self.clients.append(client)
        threading.Thread(target=self._drain, args=(client,), daemon=True).start()
        try:
            client.run()                       # this request's thread becomes the sender
        finally:
            with self._lock:
                self.clients.remove(client)

    @staticmethod
    def _drain(client: _Client) -> None:
        """Read and discard what the browser sends (pings, close) so its socket never fills; mark closed on EOF."""
        sock = client.sock
        try:
            while not client.closed:
                try:
                    data = sock.recv(4096)
                except socket.timeout:
                    continue
                if not data or data[0] & 0x0F == 0x8:   # EOF or a close frame
                    break
        except OSError:
            pass
        with client.cond:
            client.closed = True
            client.cond.notify()

    def publish(self, scene: dict, jpeg: bytes | None = None) -> int:
        """Queue a scene (and optional camera JPEG) for every viewer without blocking; returns the JSON size in bytes."""
        data = json.dumps(scene, separators=(",", ":")).encode()
        with self._lock:
            clients = list(self.clients)
        for c in clients:
            c.offer(data, jpeg)
        return len(data)

    def close(self) -> None:
        with self._lock:
            for c in self.clients:
                with c.cond:
                    c.closed = True
                    c.cond.notify()
        self.httpd.shutdown()
        self.httpd.server_close()
