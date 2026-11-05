"""Браузерный режим: тот же интерфейс в обычном браузере.

Нужен, если окно не открывается (нет WebView2 на Windows, нет Qt/GTK на Linux),
и для автоматических проверок. Сервер слушает только 127.0.0.1, а каждый запрос
к API должен нести случайный ключ, который знает только страница, — так другие
сайты в том же браузере не могут дёргать API.
"""
from __future__ import annotations

import json
import mimetypes
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")

mimetypes.add_type("font/ttf", ".ttf")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("image/svg+xml", ".svg")


def make_server(api, host: str = "127.0.0.1", port: int = 0):
    key = secrets.token_urlsafe(24)
    seen = {"t": time.time()}
    methods = {n for n in dir(api) if not n.startswith("_") and callable(getattr(api, n))}

    class Handler(BaseHTTPRequestHandler):
        server_version = "spatter"

        def log_message(self, *a):  # тихо
            pass

        def _host_ok(self) -> bool:
            h = (self.headers.get("Host") or "").split(":")[0]
            return h in ("127.0.0.1", "localhost")

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._host_ok():
                return self._send(403, b"forbidden", "text/plain")
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                    html = f.read().replace(b"%%BRIDGE_KEY%%", key.encode())
                return self._send(200, html, "text/html; charset=utf-8")
            full = os.path.normpath(os.path.join(WEB_DIR, path.lstrip("/")))
            if not full.startswith(os.path.normpath(WEB_DIR) + os.sep) or not os.path.isfile(full):
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if ctype.startswith("text/"):
                ctype += "; charset=utf-8"
            with open(full, "rb") as f:
                return self._send(200, f.read(), ctype)

        def do_POST(self):
            seen["t"] = time.time()
            if not self._host_ok() or self.headers.get("X-Spatter-Key") != key:
                return self._send(403, b'{"ok":false,"error":"forbidden"}', "application/json")
            name = self.path.split("?")[0].removeprefix("/api/")
            if name not in methods:
                return self._send(404, b'{"ok":false,"error":"no such method"}', "application/json")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                args = json.loads(self.rfile.read(n) or b"[]")
            except ValueError:
                return self._send(400, b'{"ok":false,"error":"bad json"}', "application/json")
            res = getattr(api, name)(*args if isinstance(args, list) else [args])
            return self._send(200, json.dumps(res, ensure_ascii=False, default=str).encode("utf-8"),
                              "application/json; charset=utf-8")

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    srv.last_seen = seen
    return srv, key


def serve(api, port: int = 0, open_browser: bool = True, block: bool = True, idle_exit: float | None = None):
    srv, _ = make_server(api, port=port)
    if idle_exit:
        def watchdog():
            while True:
                time.sleep(15)
                busy = any(j["state"] == "running" for j in (api.poll().get("data") or []))
                if not busy and time.time() - srv.last_seen["t"] > idle_exit:
                    print("Вкладка закрыта — выхожу.", flush=True)
                    srv.shutdown()
                    return
        threading.Thread(target=watchdog, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Spatter PTV: {url}  (Ctrl+C — выход)", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    if block:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return srv, url
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, url
