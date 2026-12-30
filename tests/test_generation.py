"""A generation job (distill-gen/v1) from the queue to the Platform, over the real gateway. The devices are stand-ins that send signed messages."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401

import hashlib
import json
import time
import unittest
from datetime import timedelta
from decimal import Decimal

from eth_account import Account
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ekido_core import distill_contract
from ekido_core.signing import sign_document
from ekido_coordinator import generation, jobs
from ekido_coordinator.agent_gateway import enrollment_document
from ekido_coordinator.jobs import StaleFencingToken
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.models import DistillationJob, JobAssignment

try:
    from sqlite_tmp import temp_sqlite_engine
except ImportError:
    from tests.sqlite_tmp import temp_sqlite_engine

try:
    from test_distillations import SEEDS, Platform, make
except ImportError:
    from tests.test_distillations import SEEDS, Platform, make

GEN = distill_contract.TEMPLATE
ROWS = '{"label":"complaint","text":"naya parcel nahi aaya"}\n'
CHECKER = "0x" + "c" * 40


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Devices:
    """What the gateway offers `Generations`, without a network."""

    def __init__(self):
        self.online, self.started, self.stopped, self.unreachable = {}, [], [], set()

    def is_connected(self, provider_id):
        return provider_id in self.online

    def offers(self, provider_id, template):
        return template in self.online.get(provider_id, ())

    def start_run(self, provider_id, config):
        if provider_id in self.unreachable:
            raise ConnectionError("gone")
        self.started.append((provider_id, config))

    def stop_run(self, provider_id, job_id, fencing_token):
        self.stopped.append((provider_id, fencing_token))


class Base(unittest.TestCase):
    def make_engine(self):
        return None

    def setUp(self):
        self.app = create_app(Settings(database_url="sqlite://", _env_file=None, distillation_enabled=True), engine=self.make_engine())
        self.client = TestClient(self.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
        self.engine = self.app.state.engine
        self.gen = self.app.state.gateway.generations
        self.platform = self.gen.platform = Platform()
        self.a, self.b, self.c = (self.provider(n) for n in "ABC")
        spec, seeds = make()
        answer = self.client.post("/distillations", json={"distillation_id": "d-1", "spec": spec, "seeds_jsonl": seeds}, headers={"host": "127.0.0.1"})
        self.job_id = answer.json()["job_id"]

    def provider(self, name):
        key = "0x" + str(ord(name) - 64) * 64
        body = {"name": name, "wallet_address": Account.from_key(key).address, "kind": "REAL", "price_per_step": "0.001"}
        return self.client.post("/providers", json=body).json()["provider_id"]

    def row(self):
        with Session(self.engine) as session:
            row = session.get(DistillationJob, self.job_id)
            session.expunge(row)
            return row

    def change(self, **values):
        with Session(self.engine) as session:
            row = session.get(DistillationJob, self.job_id)
            for name, value in values.items():
                setattr(row, name, value)
            session.commit()


class WithFakeDevices(Base):
    def setUp(self):
        super().setUp()
        self.net = self.gen.devices = Devices()
        self.net.online = {self.a: [GEN], self.b: [GEN], self.c: [GEN]}

    def place(self):
        self.gen.sweep()
        self.assertEqual(self.row().state, "RUNNING")
        return self.net.started[-1]

    def say(self, provider_id, kind, payload, token=None):
        self.gen.on_message(provider_id, "0xkey", kind, payload, self.job_id, token or self.row().fencing_token)

    def ready(self, rows=ROWS):
        provider_id, _ = self.place()
        self.say(provider_id, "gen.ready", {"rows_jsonl": rows, "report": {"generated_rows": 1}})
        return provider_id


class Placing(WithFakeDevices):
    def test_the_device_gets_the_spec_and_the_seeds_and_nothing_secret(self):
        provider_id, config = self.place()
        self.assertEqual(provider_id, self.a)
        self.assertEqual(set(config), {"job_id", "attempt", "fencing_token", "spec", "seeds_jsonl"})
        self.assertNotIn("held back ticket", json.dumps(config))  # the customer's test text

    def test_a_device_that_does_not_offer_it_never_gets_it(self):
        self.net.online = {self.a: [], self.b: ["other/v1"]}
        self.gen.sweep()
        self.assertEqual((self.row().state, self.net.started), ("QUEUED", []))

    def training_on(self, provider_id):
        with Session(self.engine) as session:
            job = jobs.create_job(session, spec={"template": "synthetic-linear/v1", "logical_batch_size": 32, "total_logical_steps": 300, "seed": 1},
                                  policy={"metric": "accuracy"}, budget=Decimal("5"), deadline_seconds=3600)
            job.state, job.fencing_token = "RUNNING", 4
            session.add(JobAssignment(job_id=job.id, provider_id=provider_id, attempt=1, fencing_token=4, exec_config={}))
            session.commit()

    def test_a_training_device_is_left_alone_and_the_other_way_round(self):
        self.training_on(self.a)
        provider_id, _ = self.place()
        self.assertEqual(provider_id, self.b)
        with Session(self.engine) as session:
            self.assertEqual(self.app.state.gateway.orchestrator.busy(session), {self.a, self.b})

    def test_a_device_just_chosen_for_training_is_left_alone(self):
        with Session(self.engine) as session:
            self.assertTrue(self.app.state.gateway.orchestrator.hold(session, self.a, "a training job"))
        self.assertEqual(self.place()[0], self.b)

    def test_no_device_for_two_hours_refunds(self):
        self.net.online = {}
        self.gen.sweep()
        self.assertEqual(self.platform.calls, [])
        self.change(created_at=generation._now() - timedelta(hours=2, minutes=1))
        self.gen.sweep()
        self.assertEqual([c[:2] for c in self.platform.calls], [("failed", "d-1")])
        self.assertEqual((self.row().state, self.row().seeds_jsonl), ("FAILED", None))

    def test_the_whole_job_ends_before_the_platform_gives_up(self):
        self.place()
        self.change(created_at=generation._now() - timedelta(hours=5, minutes=1))
        self.gen.sweep()
        self.assertEqual((self.row().state, self.platform.calls[0][0]), ("FAILED", "failed"))


class LosingADevice(WithFakeDevices):
    def test_the_next_device_goes_on_with_what_was_saved(self):
        first, config = self.place()
        self.say(first, "run.started", {})
        self.say(first, "gen.progress", {"step": 3, "progress": "saved after three"})
        self.say(first, "gen.progress", {"step": 2, "progress": "late"})  # out of order: ignored
        self.net.online.pop(first)
        self.gen.on_lost(self.job_id, config["fencing_token"], "HEARTBEAT_LOST")
        second, again = self.place()
        self.assertEqual((second != first, again["gen_progress"], again["attempt"]), (True, "saved after three", 2))
        self.assertGreater(again["fencing_token"], config["fencing_token"])

    def test_the_old_device_cannot_write_any_more(self):
        first, config = self.place()
        self.gen.on_lost(self.job_id, config["fencing_token"], "DISCONNECT")
        self.net.online.pop(first)
        self.place()
        with self.assertRaises(StaleFencingToken):
            self.say(first, "gen.ready", {"rows_jsonl": ROWS, "report": {}}, token=config["fencing_token"])
        with self.assertRaises(StaleFencingToken):  # nor with the new token, which is another device's
            self.say(first, "gen.ready", {"rows_jsonl": ROWS, "report": {}})
        self.assertEqual(self.row().state, "RUNNING")

    def test_out_of_memory_keeps_the_rows_but_not_the_device(self):
        first, _ = self.place()
        self.say(first, "gen.progress", {"step": 1, "progress": "one"})
        self.say(first, "run.exited", {"reason": "OOM"})
        second, config = self.place()
        self.assertEqual((second, config["gen_progress"]), (self.b, "one"))

    def test_an_error_starts_again_from_nothing(self):
        first, _ = self.place()
        self.say(first, "gen.progress", {"step": 1, "progress": "one"})
        self.say(first, "run.exited", {"reason": "ERROR"})
        self.assertNotIn("gen_progress", self.place()[1])

    def test_three_tries_then_a_refund(self):
        for _ in range(3):
            self.say(self.place()[0], "run.exited", {"reason": "OOM"})
        for _ in range(3):
            self.gen.sweep()
        self.assertEqual((len(self.net.started), len(self.platform.calls), self.row().state), (3, 1, "FAILED"))

    def test_a_silent_device_is_stopped_and_replaced(self):
        first, config = self.place()
        self.change(moved_at=generation._now() - timedelta(minutes=31))
        self.gen.sweep()
        self.assertEqual(self.net.stopped, [(first, config["fencing_token"])])
        self.assertEqual(self.place()[0], self.b)

    def test_after_our_own_restart_a_device_that_never_came_back_is_noticed(self):
        self.place()
        self.net.online = {}
        self.change(moved_at=generation._now() - timedelta(minutes=3))
        self.gen.sweep()
        self.assertEqual(self.row().state, "QUEUED")

    def test_a_device_that_cannot_be_reached_does_not_keep_the_job(self):
        self.net.unreachable = {self.a}
        self.gen.sweep()
        self.assertEqual((self.row().state, self.row().tries), ("QUEUED", 1))

    def test_rows_that_are_missing_or_huge_count_as_a_failed_try(self):
        for rows in ("", "x" * (generation.MAX_TEXT_BYTES + 1), "a\0b", "\ud800", 5, None):
            with self.subTest(rows=str(rows)[:5].encode("ascii", "replace")):
                self.change(state="QUEUED", tries=0, refused=None)
                self.say(self.place()[0], "gen.ready", {"rows_jsonl": rows, "report": {}})
                self.assertEqual((self.row().state, self.row().rows_jsonl), ("QUEUED", None))


class Checking(WithFakeDevices):
    def check(self, passed=True, reasons=(), rows=ROWS, token=None, address=CHECKER):
        return self.gen.checked(address, self.job_id, token or self.row().fencing_token, digest(rows), passed, list(reasons))

    def test_rows_reach_the_platform_only_after_our_check(self):
        provider_id = self.ready()
        self.say(provider_id, "run.exited", {"reason": "FINISHED"})
        self.gen.sweep()
        self.assertEqual((self.row().state, self.platform.calls), ("CHECKING", []))
        task = self.gen.claim_check(CHECKER)
        self.assertEqual((task["rows_jsonl"], task["seeds_jsonl"]), (ROWS, distill_contract.jsonl_bytes(SEEDS).decode()))
        self.assertIsNone(self.gen.claim_check("0x" + "d" * 40))  # one checker at a time
        self.assertTrue(self.check())
        self.gen.sweep()
        self.assertEqual(self.platform.calls, [("generated", "d-1", ROWS, True, [])])
        row = self.row()
        self.assertEqual((row.state, row.seeds_jsonl, row.rows_jsonl, row.progress, row.report), ("DONE", None, None, None, None))
        self.assertEqual((row.provider_id, row.signer, row.rows_sha256), (provider_id, "0xkey", digest(ROWS)))  # who made what

    def test_refused_rows_go_nowhere_and_another_device_starts_from_nothing(self):
        first = self.ready()
        self.gen.claim_check(CHECKER)
        self.assertTrue(self.check(False, ["TEST_OVERLAP"]))
        second, config = self.place()
        self.assertEqual((second != first, "gen_progress" in config, self.platform.calls), (True, False, []))

    def test_after_three_refusals_the_platform_hears_why(self):
        for _ in range(3):
            self.ready()
            self.gen.claim_check(CHECKER)
            self.check(False, ["BAD_LABEL"])
        self.gen.sweep()
        self.assertEqual(self.platform.calls, [("generated", "d-1", "", False, ["BAD_LABEL"])])

    def test_only_the_checker_that_holds_it_and_only_for_these_rows(self):
        self.ready()
        self.assertFalse(self.check())  # nobody has claimed it
        self.gen.claim_check(CHECKER)
        self.assertFalse(self.check(address="0x" + "d" * 40))
        self.assertFalse(self.check(rows="other\n"))
        self.assertFalse(self.check(token=99))
        self.assertTrue(self.check())
        self.assertFalse(self.check(False, ["BAD_LABEL"]))  # decided

    def test_a_check_without_an_answer_goes_to_another_checker(self):
        self.ready()
        self.gen.claim_check(CHECKER)
        self.change(checked_at=generation._now() - timedelta(minutes=6))
        self.assertIsNotNone(self.gen.claim_check("0x" + "d" * 40))
        self.assertFalse(self.check())

    def test_an_older_checked_job_waiting_to_report_does_not_starve_newer_checks(self):
        # First (older) job is CHECKING and already has an outcome waiting on the Platform.
        self.ready()
        self.gen.claim_check(CHECKER)
        self.check()
        self.change(created_at=generation._now() - timedelta(minutes=10), checked_at=generation._now() - timedelta(minutes=6))
        # Second (newer) job is CHECKING without an outcome.
        spec, seeds = make()
        second_id = self.client.post("/distillations", json={"distillation_id": "d-2", "spec": spec, "seeds_jsonl": seeds},
                                     headers={"host": "127.0.0.1"}).json()["job_id"]
        with Session(self.engine) as session:
            second = session.get(DistillationJob, second_id)
            second.state, second.rows_jsonl, second.report, second.signer = "CHECKING", ROWS, {"generated_rows": 1}, "0xkey"
            second.fencing_token = 1
            session.commit()
        claimed = self.gen.claim_check("0x" + "d" * 40)
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["job_id"], second_id)
        # Once the newer job has an outcome too, nothing is handed out (not even the older one after CHECK_AGAIN).
        with Session(self.engine) as session:
            second = session.get(DistillationJob, second_id)
            second.outcome = {"passed": True, "reasons": []}
            second.checked_at = generation._now() - timedelta(minutes=6)
            session.commit()
        self.change(checked_at=generation._now() - timedelta(minutes=6))
        self.assertIsNone(self.gen.claim_check("0x" + "d" * 40))

    def test_the_platform_being_down_only_delays_it(self):
        self.ready()
        self.gen.claim_check(CHECKER)
        self.check()
        self.platform.down = True
        with self.assertLogs(level="WARNING") as logs:
            self.gen.sweep()
        self.assertNotIn("parcel", "".join(logs.output))
        self.platform.down = False
        self.gen.sweep()
        self.gen.sweep()
        self.assertEqual(len(self.platform.calls), 1)

    def test_an_orphan_404_is_retried_for_one_hour_then_closed_without_customer_text(self):
        from ekido_coordinator import distillations

        class Answering:
            def __init__(self, status):
                self.status, self.calls = status, 0

            def generated(self, distillation_id, rows_jsonl, passed, reasons, *, generation_job_id=None):
                self.calls += 1
                raise distillations.PlatformRefused(self.status, f"the Platform answered {self.status}")

            def failed(self, distillation_id, reason, *, generation_job_id=None):
                self.calls += 1
                raise distillations.PlatformRefused(self.status, f"the Platform answered {self.status}")

        self.ready()
        self.gen.claim_check(CHECKER)
        self.change(moved_at=generation._now() - timedelta(hours=2))  # old move before outcome is known
        self.check()
        self.gen.platform = platform = Answering(404)
        # Right after the outcome is known: keep trying.
        with self.assertLogs(level="WARNING"):
            self.gen.sweep()
        self.assertEqual((platform.calls, self.row().state, self.row().rows_jsonl), (1, "CHECKING", ROWS))
        # Still under one hour: keep trying.
        self.change(moved_at=generation._now() - timedelta(minutes=59))
        with self.assertLogs(level="WARNING"):
            self.gen.sweep()
        self.assertEqual((platform.calls, self.row().state), (2, "CHECKING"))
        # A 500 error past one hour is still retried as today.
        self.change(moved_at=generation._now() - timedelta(minutes=61))
        self.gen.platform = err = Answering(500)
        with self.assertLogs(level="WARNING"):
            self.gen.sweep()
        self.assertEqual((err.calls, self.row().state, self.row().rows_jsonl), (1, "CHECKING", ROWS))
        # Back to 404 past one hour: close for good, drop customer text, log job id only.
        self.gen.platform = platform
        with self.assertLogs("ekido_coordinator.generation", level="WARNING") as logs:
            self.gen.sweep()
        row = self.row()
        self.assertEqual((row.state, row.seeds_jsonl, row.rows_jsonl, row.progress, row.report), ("FAILED", None, None, None, None))
        joined = "\n".join(logs.output)
        self.assertIn(self.job_id, joined)
        self.assertNotIn("parcel", joined)
        self.assertNotIn("d-1", joined)
        # Closed for good: no further calls.
        calls_before = platform.calls
        self.gen.sweep()
        self.assertEqual(platform.calls, calls_before)


class OverTheWire(Base):
    """The same through the WebSocket, with an enrolled key and signatures."""

    WORKER = "0x" + "a" * 64

    def make_engine(self):
        return temp_sqlite_engine(self)

    def sign(self, kind, payload, seq, **fields):
        message = {"v": 1, "seq": seq, "type": kind, "payload": payload, **fields}
        _, message["sig"] = sign_document(message, self.WORKER)
        return message

    def connect(self, socket):
        address = Account.from_key(self.WORKER).address
        _, enrollment = sign_document(enrollment_document(self.a, address), "0x" + "1" * 64)
        socket.send_json(self.sign("agent.hello", {"provider_id": self.a, "worker_key": address, "enrollment_sig": enrollment, "workloads": [GEN], "running": None}, 1))
        self.assertEqual(socket.receive_json()["type"], "agent.welcome")

    def until(self, state):
        end = time.monotonic() + 10
        while self.row().state != state and time.monotonic() < end:
            time.sleep(0.02)
        self.assertEqual(self.row().state, state)

    def test_from_the_command_to_the_result(self):
        with self.client, self.client.websocket_connect(WS) as socket:
            self.connect(socket)
            self.gen.sweep()
            command = socket.receive_json()
            self.assertEqual((command["type"], command["payload"]["config"]["spec"]["template"]), ("cmd.start_run", GEN))
            job = {"job_id": self.job_id, "fencing_token": command["fencing_token"]}
            socket.send_json(self.sign("gen.progress", {"step": 1, "total_steps": 30, "progress": "one"}, 2, **job))
            forged = self.sign("gen.ready", {"rows_jsonl": ROWS, "report": {}}, 3, **job)
            forged["payload"]["rows_jsonl"] = "changed on the way\n"
            socket.send_json(forged)
            self.assertEqual(socket.receive_json()["payload"]["error"], "BAD_SIGNATURE")
            socket.send_json(self.sign("gen.ready", {"rows_jsonl": ROWS, "report": {}}, 4, **job))
            self.until("CHECKING")
            self.assertEqual((self.row().rows_jsonl, self.row().signer), (ROWS, Account.from_key(self.WORKER).address.lower()))

    def test_a_lost_connection_frees_the_job(self):
        with self.client, self.client.websocket_connect(WS) as socket:
            self.connect(socket)
            self.gen.sweep()
            self.until("RUNNING")
            socket.close()
            self.until("QUEUED")

    def test_a_device_with_an_old_token_is_told_to_stop(self):
        with self.client, self.client.websocket_connect(WS) as socket:
            self.connect(socket)
            self.gen.sweep()
            socket.receive_json()
            socket.send_json(self.sign("gen.progress", {"step": 1, "progress": "x"}, 2, job_id=self.job_id, fencing_token=77))
            self.assertEqual(socket.receive_json()["type"], "cmd.stop_run")

    def test_the_check_routes_need_a_verifier_session(self):
        body = {"address": CHECKER, "job_id": self.job_id, "fencing_token": 1, "rows_sha256": "0" * 64, "passed": True, "reasons": []}
        self.assertIn(self.client.post("/verifier/generations/claim", json={"address": CHECKER}).status_code, (401, 403))
        self.assertIn(self.client.post("/verifier/generations", json=body).status_code, (401, 403))


WS = "/agent/ws"

if __name__ == "__main__":
    unittest.main()
