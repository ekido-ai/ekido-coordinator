try:
    import wrapper_setup  # noqa: F401
except ImportError:
    from tests import wrapper_setup  # noqa: F401

import asyncio
import json
import unittest
from unittest.mock import MagicMock, patch
from uuid import UUID

import httpx
from fastapi import WebSocket
from fastapi.testclient import TestClient

from ekido_coordinator.agent_gateway import Connection
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.request_id import request_id
from ekido_coordinator.chain_index import RpcLogs
from ekido_coordinator.distillations import PlatformReports
from ekido_coordinator.erasure_worker import HttpPlatformClient
from ekido_coordinator.fiat_settlement import HttpPlatformPayments

BASE = "https://internal.example"
HEADERS = {"X-Request-Id": "trace-123"}


class RequestIds(unittest.TestCase):
    def setUp(self):
        self.app = create_app(Settings(database_url="sqlite://", _env_file=None, demo_mode=True, rate_limit_reads_per_minute=1))
        self.client = TestClient(self.app, base_url="http://localhost", client=("127.0.0.1", 8000),
                                 headers=HEADERS, raise_server_exceptions=False)
        self.logs = self.enterContext(self.assertLogs("ekido.request", "INFO"))

    def check(self, response, status):
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.headers["x-request-id"], "trace-123")

    def test_visible_ascii_and_bad_ids(self):
        async def check_ids():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://localhost") as client:
                for value in (b"!", b"~" * 128, b"", b"x y", b"x" * 129, b"x\x01", b"\x7f", b"\xc3\xa9", b"a\nb", None):
                    headers = {} if value is None else {b"x-request-id": value}
                    response = await client.get("/healthz", headers=headers)
                    actual = response.headers["x-request-id"]
                    if value in (b"!", b"~" * 128):
                        self.assertEqual(actual, value.decode())
                    else:
                        self.assertEqual(UUID(actual).version, 4)
                self.assertIsNone(request_id.get())

        asyncio.run(check_ids())

    def test_refusals_and_preflight(self):
        self.check(self.client.get("/missing/private-value"), 404)
        self.assertEqual(json.loads(self.logs.records[-1].getMessage())["path"], "unmatched")
        self.assertNotIn("private-value", self.logs.output[-1])
        self.check(self.client.options("/healthz", headers={"Origin": "https://unknown.example", "Access-Control-Request-Method": "GET"}), 400)
        remote = TestClient(self.app, client=("192.0.2.1", 5000), headers=HEADERS)
        self.check(remote.get("/jobs"), 401)
        self.check(remote.get("/jobs"), 429)

    def test_only_the_template_and_exception_type_are_logged(self):
        @self.app.post("/invite/{secret}")
        def invite(secret: str, count: int):
            raise ValueError("private-message")

        path = "/invite/private-path?token=private-query"
        self.check(self.client.post(path), 422)
        response = self.client.post(path + "&count=1", headers={"Authorization": "Bearer private-header"}, json={"email": "private@example.com"})
        self.check(response, 500)
        self.assertEqual(response.text, "Internal Server Error")
        self.assertEqual(len(self.logs.records), 2)
        for record, status in zip(self.logs.records, [422, 500]):
            self.assertNotIn("private", record.getMessage())
            data = json.loads(record.getMessage())
            self.assertEqual((data["method"], data["path"], data["status"]), ("POST", "/invite/{secret}", status))
            self.assertEqual(data["request_id"], record.request_id)
            self.assertEqual(record.request_id, "trace-123")
            self.assertGreaterEqual(data["duration_ms"], 0)
        self.assertEqual(data["exception"], "ValueError")

    def test_parallel_requests(self):
        async def run():
            both = asyncio.Barrier(2)

            @self.app.get("/parallel")
            async def parallel():
                await asyncio.wait_for(both.wait(), 5)
                return await asyncio.to_thread(request_id.get)

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://localhost") as client:
                responses = await asyncio.gather(*(client.get("/parallel", headers={"X-Request-Id": i}) for i in ("one", "two")))
                self.assertEqual([(r.json(), r.headers["x-request-id"]) for r in responses], [("one", "one"), ("two", "two")])

        asyncio.run(run())
        self.assertCountEqual([r.request_id for r in self.logs.records], ["one", "two"])

    def test_websocket_context_without_http_log(self):
        gateway = self.app.state.gateway
        seen = []

        def finished(job_id, token, *, background):
            seen.append(request_id.get())

        @self.app.websocket("/socket")
        async def socket(ws: WebSocket):
            await ws.accept()
            connection = Connection("provider", "worker", ws, "token")
            await gateway._on_exit(connection, asyncio.get_running_loop(), "job", 1, {"reason": "FINISHED"})
            await ws.send_text(request_id.get())
            await ws.close()

        with patch.object(gateway.orchestrator, "on_run_finished", finished), self.client.websocket_connect("ws://127.0.0.1:8000/socket", headers=HEADERS) as ws:
            self.assertEqual(ws.receive_text(), "trace-123")
        self.assertEqual(seen, ["trace-123"])
        self.assertFalse(self.logs.records)
        self.check(self.client.get("/healthz"), 200)

    def test_only_internal_calls_in_a_request_get_the_id(self):
        @self.app.get("/calls")
        def calls():
            HttpPlatformPayments(BASE, "token", opener=internal).order("job")
            HttpPlatformClient(BASE, "token", opener=internal).tasks()
            PlatformReports(BASE, "token", opener=internal).failed("job", "failure")
            RpcLogs("https://rpc.example").call("eth_blockNumber", [])

        with patch("urllib.request.urlopen") as outside:
            internal = MagicMock()
            internal.return_value.__enter__.return_value.read.return_value = b"{}"
            outside.return_value.__enter__.return_value.read.return_value = b'{"result": 1}'
            self.check(self.client.get("/calls"), 200)
            self.assertEqual(internal.call_count, 3)
            HttpPlatformClient(BASE, "token", opener=internal).tasks()
            for call in internal.call_args_list[:-1]:
                self.assertEqual(call.args[0].get_header("X-request-id"), "trace-123")
            self.assertFalse(internal.call_args.args[0].has_header("X-request-id"))
            self.assertFalse(outside.call_args.args[0].has_header("X-request-id"))
