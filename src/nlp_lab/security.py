"""Controles simples de segurança para a demonstração hospedada."""

import json
import time
from collections import deque
from threading import Lock


class InMemoryRateLimiter:
    """Limite deslizante por endereço, best-effort e por processo."""

    def __init__(self, limit: int = 10, window_seconds: int = 60, max_clients: int = 4096):
        self.limit = limit
        self.window_seconds = window_seconds
        self.max_clients = max_clients
        self._events: dict[str, deque[float]] = {}
        self._lock = Lock()
        self._checks = 0

    def allow(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            self._checks += 1
            if self._checks % 64 == 0:
                for key, events in list(self._events.items()):
                    while events and events[0] <= cutoff:
                        events.popleft()
                    if not events:
                        del self._events[key]

            events = self._events.get(client_key)
            if events is None:
                if len(self._events) >= self.max_clients:
                    return False, self.window_seconds
                events = self._events[client_key] = deque()

            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                retry_after = max(1, int(events[0] + self.window_seconds - now))
                return False, retry_after
            events.append(now)
            return True, 0


class RequestBodyLimitMiddleware:
    """Rejeita corpos grandes antes de o JSON ser carregado pela aplicação."""

    def __init__(self, app, max_body_bytes: int = 32 * 1024):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                declared_length = int(content_length)
                if declared_length < 0:
                    raise ValueError
            except ValueError:
                await self._reject(send, 400, "Cabeçalho Content-Length inválido.")
                return
            if declared_length > self.max_body_bytes:
                await self._reject(send, 413, "Corpo da solicitação muito grande.")
                return

        # Also enforce the cap for chunked requests without Content-Length.
        chunks = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_body_bytes:
                await self._reject(send, 413, "Corpo da solicitação muito grande.")
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break

        sent = False

        async def replay_receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)

    async def _reject(self, send, status_code: int, detail: str):
        body = json.dumps({"detail": detail}, ensure_ascii=False).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"cache-control", b"no-store"),
                (b"x-content-type-options", b"nosniff"),
            ],
        })
        await send({"type": "http.response.body", "body": body})


class SecurityHeadersMiddleware:
    def __init__(self, app, production: bool = False):
        self.app = app
        self.production = production

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        additions = {
            b"x-content-type-options": b"nosniff",
            b"x-frame-options": b"DENY",
            b"referrer-policy": b"no-referrer",
            b"permissions-policy": b"camera=(), microphone=(), geolocation=()",
            b"content-security-policy": (
                b"default-src 'self'; base-uri 'self'; object-src 'none'; frame-ancestors 'none'; "
                b"script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                b"font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'"
            ),
        }
        if self.production:
            additions[b"strict-transport-security"] = b"max-age=31536000"
        if scope.get("path", "").startswith("/api/") or scope.get("method") in {
            "POST", "PUT", "PATCH"
        }:
            additions[b"cache-control"] = b"no-store"

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {name.lower() for name, _ in headers}
                headers.extend(
                    (name, value) for name, value in additions.items() if name not in existing
                )
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
