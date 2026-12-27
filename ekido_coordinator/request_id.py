"""Follow one request across the two services without logging customer data."""

import json
import logging
from contextvars import ContextVar
from time import perf_counter
from urllib.request import Request
from uuid import uuid4

from fastapi import FastAPI
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


class RequestIdFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_id.get()
        return True


log = logging.getLogger("ekido.request")
log.setLevel(logging.INFO)
log.propagate = False
log.addFilter(RequestIdFilter())
if not log.handlers:
    log.addHandler(logging.StreamHandler())


def forward_request_id(request: Request) -> None:
    """Only for internal calls. A redirect must not take the ID elsewhere."""
    if current := request_id.get():
        request.add_unredirected_header("X-Request-Id", current)


class RequestIdMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)

        current = Headers(raw=scope.get("headers", [])).get("x-request-id", "")
        if not 1 <= len(current) <= 128 or not all("!" <= c <= "~" for c in current):
            current = str(uuid4())
        token = request_id.set(current)
        try:
            if scope["type"] == "websocket":
                return await self.app(scope, receive, send)

            started = perf_counter()
            fields = {"method": scope["method"], "status": 500, "request_id": current}

            async def send_response(message: Message) -> None:
                if message["type"] == "http.response.start":
                    fields["status"] = message["status"]
                    MutableHeaders(scope=message)["x-request-id"] = current
                await send(message)

            try:
                await self.app(scope, receive, send_response)
            except Exception as exc:
                fields["exception"] = type(exc).__name__
                raise
            finally:
                fields["duration_ms"] = round((perf_counter() - started) * 1000, 3)
                fields["path"] = getattr(scope.get("route"), "path", "unmatched")
                log.info(json.dumps(fields))
        finally:
            request_id.reset(token)


class RequestApp(FastAPI):
    def build_middleware_stack(self) -> ASGIApp:
        """Wrap Starlette's own 500 responses as well as all user middleware."""
        return RequestIdMiddleware(super().build_middleware_stack())
