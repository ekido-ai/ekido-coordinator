"""A device may fetch only the files of the job it is running, or is being tried out for. Anyone can join as a provider, and a job's
public page shows its dataset's hash, so without this a stranger could fetch a customer's rows (or model) by that hash."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module>
    from tests import wrapper_setup  # noqa: F401
import asyncio
import hashlib
import tempfile
import unittest
from decimal import Decimal
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ekido_coordinator import jobs
from ekido_coordinator.agent_gateway import Connection
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.models import Job, Provider, Wallet

ROWS, OTHER_ROWS, WEIGHTS = b'{"text": "a customer row"}\n', b'{"text": "another customer"}\n', b"weights of a checkpoint"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def spec(data):
    return {"template": "llm-lora/v1", "total_logical_steps": 10, "dataset": {"sha256": sha(data), "bytes": len(data)}}


class ArtifactAccess(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.app = create_app(Settings(database_url="sqlite://", artifact_dir=folder.name, demo_mode=True, _env_file=None))
        self.gateway = self.app.state.gateway
        self.client = TestClient(self.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
        for data in (ROWS, OTHER_ROWS):
            self.assertEqual(self.client.put(f"/datasets/{sha(data)}", content=data).status_code, 201)
        with Session(self.app.state.engine) as session:
            wallet = Wallet(address="0x" + "1" * 40, role="provider")
            session.add(wallet)
            session.flush()
            providers = [Provider(name=name, wallet_id=wallet.id, kind="REAL", price_per_step=Decimal("0.001")) for name in ("runner", "stranger")]
            session.add_all(providers)
            session.flush()
            self.runner, self.stranger = (p.id for p in providers)
            mine, other = (jobs.create_job(session, spec=spec(data), policy={}, budget=Decimal("5"), deadline_seconds=1800) for data in (ROWS, OTHER_ROWS))
            self.job, self.other = mine.id, other.id
            jobs.assign(session, mine, self.runner, {})
            mine.state, self.token = "ASSIGNED", mine.fencing_token
            session.commit()
        for provider in (self.runner, self.stranger):
            self.gateway.upload_tokens[f"token-{provider}"] = provider
            self.gateway.connections[provider] = Connection(provider, "0x" + "2" * 40, AsyncMock(), f"token-{provider}")
        self.assertEqual(self.client.put(f"/artifacts/{sha(WEIGHTS)}", content=WEIGHTS, headers=self.auth(self.runner)).status_code, 201)

    def auth(self, provider):
        return {"Authorization": f"Bearer token-{provider}"}

    def get(self, provider, data, path=""):
        return self.client.get(f"/artifacts/{sha(data)}{path}", headers=self.auth(provider)).status_code

    def change(self, **values):
        with Session(self.app.state.engine) as session:
            for name, value in values.items():
                setattr(session.get(Job, self.job), name, value)
            session.commit()

    def test_only_the_device_that_runs_the_job_gets_its_data(self):
        self.assertEqual(self.get(self.runner, ROWS), 200)
        for path in ("", "/download-url"):
            self.assertEqual(self.get(self.stranger, ROWS, path), 403)
            self.assertEqual(self.get(self.runner, OTHER_ROWS, path), 403)  # running one job opens nothing of another
            self.assertEqual(self.get(self.stranger, WEIGHTS, path), 403)

    def test_a_replaced_device_and_a_finished_job_get_nothing_more(self):
        self.change(fencing_token=self.token + 1)
        self.assertEqual(self.get(self.runner, ROWS), 403)
        self.change(fencing_token=self.token)
        self.assertEqual(self.get(self.runner, ROWS), 200)
        for state in ("VALIDATING", "COMPLETED", "SETTLED", "REFUNDED", "FAILED"):
            self.change(state=state)
            self.assertEqual(self.get(self.runner, ROWS), 403, state)

    def test_a_probe_opens_the_data_only_while_it_runs(self):
        seen = []

        def answer(provider, kind, payload, **_):
            seen.append(self.get(provider, ROWS))
            seen.append(self.get(provider, OTHER_ROWS))
            self.gateway._pending_probes[payload["request_id"]].set_result({"ok": True})

        with patch.object(self.gateway, "_send_blocking", answer):
            self.assertTrue(self.gateway.probe(self.stranger, {"spec": spec(ROWS)}).ok)
        self.assertEqual(seen, [200, 403])
        self.assertEqual(self.get(self.stranger, ROWS), 403)

    def test_a_replacement_gets_the_checkpoint_it_starts_from(self):
        def start(files):
            config = {"job_id": self.job, "fencing_token": self.token, "spec": spec(ROWS), "resume_manifest": {"files": files}}
            with patch.object(self.gateway, "_send_blocking"):
                self.gateway.start_run(self.runner, config)

        start({"trainable.safetensors": {"sha256": sha(WEIGHTS), "bytes": len(WEIGHTS)}})
        self.assertEqual(self.get(self.runner, WEIGHTS), 200)
        with patch.object(self.gateway, "_send_blocking"):
            self.gateway.stop_run(self.runner, self.job, self.token)
        self.assertEqual(self.get(self.runner, WEIGHTS), 403)
        # A dishonest device could name another customer's dataset as a file of its own checkpoint and be handed it on a resume.
        start({"optimizer.safetensors": {"sha256": sha(OTHER_ROWS), "bytes": len(OTHER_ROWS)}})
        self.assertEqual(self.get(self.runner, OTHER_ROWS), 403)

    def test_a_reconnected_device_keeps_the_files_of_its_run(self):
        from starlette.websockets import WebSocketDisconnect

        config = {"job_id": self.job, "fencing_token": self.token, "spec": spec(ROWS), "resume_manifest": {"files": {"a": {"sha256": sha(WEIGHTS)}}}}
        with patch.object(self.gateway, "_send_blocking"):
            self.gateway.start_run(self.runner, config)
        seen, socket = [], AsyncMock()

        async def receive():
            if socket.receive_json.await_count == 1:
                return {"type": "agent.hello", "seq": 1}
            seen.append(self.gateway.may_read(self.runner, sha(WEIGHTS)))
            raise WebSocketDisconnect()

        socket.receive_json.side_effect = receive
        with patch.object(self.gateway, "_authenticate_hello", return_value=(self.runner, "0x" + "2" * 40)):
            asyncio.run(self.gateway.handle(socket))
        self.assertEqual(seen, [True])

    def test_our_verifiers_read_every_file(self):
        self.gateway.upload_tokens["v"] = "verifier:0x" + "9" * 40
        for data in (ROWS, OTHER_ROWS, WEIGHTS):
            self.assertEqual(self.client.get(f"/artifacts/{sha(data)}", headers={"Authorization": "Bearer v"}).content, data)


if __name__ == "__main__":
    unittest.main()
