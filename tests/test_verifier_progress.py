"""In-memory verifier evaluation progress: auth, validation, monotonicity, slowest choice, and null cases."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import time
import unittest
from decimal import Decimal

from eth_account import Account
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ekido_core.signing import sign_document
from ekido_coordinator import jobs
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.models import DashboardEventRow
from ekido_coordinator.quality_service import EvaluationTask

KEYS = ["0x" + c * 64 for c in "abc"]
ADDRESSES = [Account.from_key(key).address for key in KEYS]
PROGRESS_URL = "/verifier/tasks/progress"


class VerifierProgressTest(unittest.TestCase):
    def setUp(self):
        self.app = create_app(Settings(database_url="sqlite://", verifier_addresses=",".join(ADDRESSES[:2]), verifier_quorum=2, _env_file=None))
        self.client = TestClient(self.app, base_url="http://192.168.1.2:8000", client=("192.168.1.3", 50000))
        self.quality = self.app.state.gateway.orchestrator.quality
        with Session(self.app.state.engine) as s:
            self.job_id = jobs.create_job(s, spec={}, policy={}, budget=Decimal("5"), deadline_seconds=600).id
            s.commit()
        self.task = EvaluationTask("task-final", self.job_id, "a" * 64, None, True)
        self.quality.tasks[self.task.task_id] = self.task

    def login(self, index=0):
        message = {"kind": "gpuchain.verifier.session.v1", "address": ADDRESSES[index], "ts": int(time.time())}
        _, signature = sign_document(message, KEYS[index])
        res = self.client.post("/verifier/session", json={"message": message, "signature": signature})
        self.assertEqual(res.status_code, 200, res.text)
        return {"Authorization": "Bearer " + res.json()["token"]}

    def send(self, headers, done, total, address=0, task_id=None):
        return self.client.post(
            PROGRESS_URL,
            json={"address": ADDRESSES[address], "task_id": task_id or self.task.task_id, "done": done, "total": total},
            headers=headers,
        )

    def get_job(self):
        local = TestClient(self.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
        res = local.get(f"/jobs/{self.job_id}")
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()

    def test_refusals_require_a_session_and_only_accept_known_codes_and_jobs(self):
        url = "/verifier/refusals"
        body = {"job_id": self.job_id, "kind": "evaluation", "code": "KEY_REFUSED"}
        self.assertEqual(self.client.post(url, json=body).status_code, 401)
        self.app.state.gateway.upload_tokens["provider"] = "provider"
        self.assertEqual(self.client.post(url, json=body, headers={"Authorization": "Bearer provider"}).status_code, 403)
        headers = self.login()
        for change in ({"kind": "other"}, {"code": "a path"}, {"detail": "customer data"}, {"address": ADDRESSES[1]}):
            self.assertEqual(self.client.post(url, json={**body, **change}, headers=headers).status_code, 422)
        self.assertEqual(self.client.post(url, json={**body, "job_id": "missing"}, headers=headers).status_code, 404)
        with self.assertLogs("ekido_coordinator.main", level="WARNING") as logs:
            for signer in (headers, headers, self.login(1)):
                self.assertEqual(self.client.post(url, json=body, headers=signer).status_code, 200)
        self.assertEqual(len(logs.output), 2)
        self.assertEqual(self.task.reports, [])
        self.assertFalse(self.task.done.is_set())
        self.assertNotIn("KEY_REFUSED", str(self.get_job()))

    def test_refusals_use_the_write_limit(self):
        app = create_app(Settings(database_url="sqlite://", verifier_addresses=",".join(ADDRESSES), rate_limit_writes_per_minute=1, _env_file=None))
        app.state.gateway.upload_tokens["session"] = "verifier:" + ADDRESSES[0].lower()
        client = TestClient(app, client=("192.168.1.3", 50000))
        body = {"job_id": "missing", "kind": "evaluation", "code": "INVALID_TASK"}
        for expected in (404, 429):
            response = client.post("/verifier/refusals", headers={"Authorization": "Bearer session"}, json=body)
            self.assertEqual(response.status_code, expected)

    def test_only_operator_token_shows_last_200_distinct_refusals(self):
        app = create_app(Settings(database_url="sqlite://", verifier_addresses=",".join(ADDRESSES), api_token="operator",
                                  open_api=True, _env_file=None))
        client = TestClient(app, client=("127.0.0.1", 50000))
        app.state.gateway.upload_tokens["session"] = "verifier:" + ADDRESSES[0].lower()
        with Session(app.state.engine) as s:
            ids = [jobs.create_job(s, spec={}, policy={}, budget=Decimal("5"), deadline_seconds=600).id for _ in range(15)]
            s.commit()
        with self.assertLogs("ekido_coordinator.main", level="WARNING"):
            for job_id in ids:
                for kind in ("verdict", "evaluation"):
                    for code in ("NO_CHAIN_CONFIG", "NO_LOCAL_REPORT", "SECOND_VERDICT", "INPUTS_MISMATCH", "INVALID_TASK", "KEY_REFUSED", "OTHER"):
                        response = client.post("/verifier/refusals", headers={"Authorization": "Bearer session"},
                                               json={"job_id": job_id, "kind": kind, "code": code})
                        self.assertEqual(response.status_code, 200)
        self.assertNotIn("refusals", client.get("/verifiers/status").json())
        records = client.get("/verifiers/status", headers={"Authorization": "Bearer operator"}).json()["refusals"]
        self.assertEqual(len(records), 200)
        self.assertEqual(records[0]["code"], "INPUTS_MISMATCH")
        self.assertEqual(records[-1]["job_id"], ids[-1])
        self.assertEqual(records[-1]["verifier"], ADDRESSES[0].lower())

    def test_normal_progress_is_in_memory_and_never_exposes_verifier_or_score(self):
        self.task.claimed_by.add(ADDRESSES[0].lower())
        with Session(self.app.state.engine) as s:
            before_events = s.scalar(select(func.count()).select_from(DashboardEventRow))
        res = self.send(self.login(0), 5, 20)
        self.assertEqual(res.status_code, 200, res.text)
        job = self.get_job()
        self.assertEqual(job["check_progress"], {"done": 5, "total": 20})
        self.assertEqual(set(job["check_progress"]), {"done", "total"})
        self.assertNotIn(ADDRESSES[0].lower(), str(job["check_progress"]).lower())
        with Session(self.app.state.engine) as s:
            after_events = s.scalar(select(func.count()).select_from(DashboardEventRow))
        self.assertEqual(after_events, before_events)

    def test_auth_and_api_guard_match_other_verifier_routes(self):
        self.task.claimed_by.add(ADDRESSES[0].lower())
        anon = self.send({}, 1, 10)
        self.assertEqual(anon.status_code, 401)
        self.assertNotIn("API_LOCKED", anon.text)
        self.assertEqual(self.send({"Authorization": "Bearer bad"}, 1, 10).status_code, 401)
        self.assertEqual(self.send(self.login(0), 1, 10, address=1).status_code, 403)
        self.assertEqual(self.send(self.login(0), 1, 10, address=2).status_code, 403)
        self.app.state.gateway.upload_tokens["provider-tok"] = "provider"
        self.assertEqual(self.send({"Authorization": "Bearer provider-tok"}, 1, 10).status_code, 403)

    def test_validation_rejects_bad_bounds_and_non_integers(self):
        self.task.claimed_by.add(ADDRESSES[0].lower())
        headers = self.login(0)
        bad_payloads = [
            {"address": ADDRESSES[0], "task_id": self.task.task_id, "done": -1, "total": 10},
            {"address": ADDRESSES[0], "task_id": self.task.task_id, "done": 11, "total": 10},
            {"address": ADDRESSES[0], "task_id": self.task.task_id, "done": 0, "total": 0},
            {"address": ADDRESSES[0], "task_id": self.task.task_id, "done": 0, "total": 100_001},
            {"address": ADDRESSES[0], "task_id": self.task.task_id, "done": 1.5, "total": 10},
            {"address": ADDRESSES[0], "task_id": self.task.task_id, "done": True, "total": 10},
            {"address": ADDRESSES[0], "task_id": self.task.task_id, "done": "1", "total": 10},
            {"address": ADDRESSES[0], "task_id": self.task.task_id, "done": 1, "total": 10, "score": 0.9},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post(PROGRESS_URL, json=payload, headers=headers).status_code, 422)
        self.assertEqual(self.task.progress, {})

    def test_unclaimed_unknown_reported_and_done_tasks_get_409_and_change_nothing(self):
        headers0 = self.login(0)
        headers1 = self.login(1)
        # Unclaimed task.
        self.assertEqual(self.send(headers0, 1, 10).status_code, 409)
        self.assertEqual(self.task.progress, {})
        # Unknown task.
        self.assertEqual(self.send(headers0, 1, 10, task_id="missing").status_code, 409)
        # Claimed by 0 only; 1 gets 409.
        self.task.claimed_by.add(ADDRESSES[0].lower())
        self.assertEqual(self.send(headers1, 1, 10, address=1).status_code, 409)
        self.assertEqual(self.send(headers0, 3, 10).status_code, 200)
        # Once 0 has reported, further progress gets 409 and does not change stored value.
        self.task.reports.append({"signer": ADDRESSES[0].lower()})
        self.assertEqual(self.send(headers0, 9, 10).status_code, 409)
        self.assertEqual(self.task.progress[ADDRESSES[0].lower()], (3, 10))
        # Once task is done, 409.
        self.task.reports.clear()
        self.task.done.set()
        self.assertEqual(self.send(headers0, 8, 10).status_code, 409)
        self.assertEqual(self.task.progress[ADDRESSES[0].lower()], (3, 10))

    def test_done_never_goes_backwards_for_same_total(self):
        self.task.claimed_by.add(ADDRESSES[0].lower())
        headers = self.login(0)
        self.assertEqual(self.send(headers, 10, 20).status_code, 200)
        self.assertEqual(self.send(headers, 4, 20).status_code, 200)
        self.assertEqual(self.get_job()["check_progress"], {"done": 10, "total": 20})
        # Same total, higher done advances.
        self.assertEqual(self.send(headers, 12, 20).status_code, 200)
        self.assertEqual(self.get_job()["check_progress"], {"done": 12, "total": 20})
        # Different total replaces cleanly.
        self.assertEqual(self.send(headers, 2, 40).status_code, 200)
        self.assertEqual(self.get_job()["check_progress"], {"done": 2, "total": 40})

    def test_slowest_unreported_verifier_is_chosen(self):
        self.task.claimed_by.update({ADDRESSES[0].lower(), ADDRESSES[1].lower()})
        h0, h1 = self.login(0), self.login(1)
        self.assertEqual(self.send(h0, 15, 20, address=0).status_code, 200)
        self.assertEqual(self.send(h1, 6, 20, address=1).status_code, 200)
        self.assertEqual(self.get_job()["check_progress"], {"done": 6, "total": 20})
        # Different totals: 5/10 (50%) vs 8/20 (40%) -> slowest is 8/20.
        self.assertEqual(self.send(h0, 5, 10, address=0).status_code, 200)
        self.assertEqual(self.send(h1, 8, 20, address=1).status_code, 200)
        self.assertEqual(self.get_job()["check_progress"], {"done": 8, "total": 20})
        # Once the slower verifier reports, only the remaining unreported verifier counts.
        self.task.reports.append({"signer": ADDRESSES[1].lower()})
        self.assertEqual(self.get_job()["check_progress"], {"done": 5, "total": 10})
        # Once every claimed verifier has reported, check_progress is None.
        self.task.reports.append({"signer": ADDRESSES[0].lower()})
        self.assertIsNone(self.get_job()["check_progress"])

    def test_null_cases(self):
        # No progress sent yet.
        self.task.claimed_by.add(ADDRESSES[0].lower())
        self.assertIsNone(self.get_job()["check_progress"])
        # Non-final check is ignored.
        self.task.is_final = False
        self.assertEqual(self.send(self.login(0), 5, 10).status_code, 200)
        self.assertIsNone(self.get_job()["check_progress"])
        # Final check completed.
        self.task.is_final = True
        self.assertEqual(self.get_job()["check_progress"], {"done": 5, "total": 10})
        self.task.done.set()
        self.assertIsNone(self.get_job()["check_progress"])
        # Coordinator without verifiers configured returns null.
        no_verifiers = create_app(Settings(database_url="sqlite://", _env_file=None))
        with Session(no_verifiers.state.engine) as s:
            job_id = jobs.create_job(s, spec={}, policy={}, budget=Decimal("5"), deadline_seconds=600).id
            s.commit()
        local = TestClient(no_verifiers, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
        self.assertIsNone(local.get(f"/jobs/{job_id}").json()["check_progress"])


if __name__ == "__main__":
    unittest.main()
