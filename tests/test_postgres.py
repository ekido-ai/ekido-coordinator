"""Runs against a real Postgres when TEST_DATABASE_URL is set (CI's Postgres job, after `alembic upgrade head`).

SQLite accepts things Postgres refuses: over-long strings, loose types, some constraint orders. These tests push the
main write paths through Postgres. Each test runs inside a transaction that is rolled back, so they leave no rows.
The URL connects as the coordinator's own user, whose search_path is the `coordinator` schema.
"""
try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import os
import unittest
from decimal import Decimal

from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session

from ekido_coordinator import jobs
from ekido_coordinator.models import Base, Job, JobTransition, Settlement

URL = os.environ.get("TEST_DATABASE_URL", "")


@unittest.skipUnless(URL.startswith("postgresql"), "set TEST_DATABASE_URL to a migrated Postgres database")
class OnPostgres(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(URL)

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        self.connection = self.engine.connect()
        self.outer = self.connection.begin()
        # Commits inside the code under test become savepoints; the outer rollback removes everything.
        self.session = Session(bind=self.connection, join_transaction_mode="create_savepoint")

    def tearDown(self):
        self.session.close()
        self.outer.rollback()
        self.connection.close()

    def test_migrations_created_every_table_the_models_define(self):
        existing = set(inspect(self.connection).get_table_names())
        self.assertEqual(set(Base.metadata.tables) - existing, set())

    def test_the_account_tables_are_gone(self):
        # Sign-in, teams and keys moved to the Platform API (migration 0002).
        existing = set(inspect(self.connection).get_table_names())
        self.assertFalse({"user_emails", "orgs", "api_keys", "web_sessions"} & existing)

    def test_tables_live_in_the_coordinator_schema(self):
        self.assertEqual(self.connection.execute(text("select current_schema()")).scalar(), "coordinator")

    def test_jobs_keep_json_decimals_and_transitions(self):
        job = jobs.create_job(self.session, spec={"template": "synthetic-linear/v1", "nested": {"a": [1, 2]}}, policy={"q": 0.9}, budget=Decimal("5.123456"), deadline_seconds=600)
        self.session.add(JobTransition(job_id=job.id, seq=99, from_state="OPEN", to_state="CANCELLED"))
        self.session.commit()
        fresh = self.session.get(Job, job.id)
        self.assertEqual(fresh.spec["nested"], {"a": [1, 2]})
        self.assertEqual(fresh.budget, Decimal("5.123456"))

    def test_erased_job_no_longer_keeps_its_dataset(self):
        import tempfile
        from datetime import datetime, timezone
        from pathlib import Path
        from unittest.mock import Mock

        from ekido_coordinator.artifacts import ArtifactStore
        from ekido_coordinator.erasure_worker import ErasureWorker
        from ekido_coordinator.retention import keep_set

        digest = "e" * 64
        job = jobs.create_job(self.session, spec={"dataset": {"sha256": digest}}, policy={}, budget=Decimal("1"), deadline_seconds=600)
        job_id = job.id
        self.session.commit()
        platform = Mock()
        platform.tasks.return_value = [{"kind": "job_data", "id": "task", "ref": job_id}]
        with tempfile.TemporaryDirectory() as root:
            store = ArtifactStore(Path(root) / "artifacts")
            path = store.path_for(digest)
            path.parent.mkdir()
            path.write_bytes(b"rows")
            worker = ErasureWorker(self.connection, platform, store)
            self.assertEqual(worker.run_once()["done"], 1)
            self.assertFalse(path.exists())
        self.assertIsNotNone(self.session.get(Job, job_id).data_erased_at)
        self.assertNotIn(digest, keep_set(self.session, datetime.now(timezone.utc)))

    def test_long_status_values_fit(self):
        # AWAITING_SIGNATURES (19 characters) stopped the live data copy on 16 Nov: it was a String(16) column.
        job = jobs.create_job(self.session, spec={"template": "synthetic-linear/v1"}, policy={}, budget=Decimal("1"), deadline_seconds=600)
        self.session.add(Settlement(job_id=job.id, verdict={"accepted": True}, status="AWAITING_SIGNATURES"))
        self.session.commit()
        widths = {c["name"]: getattr(c["type"], "length", None) for c in inspect(self.connection).get_columns("settlements")}
        self.assertEqual(widths["status"], 32)
        stored = self.session.execute(select(Settlement.status).where(Settlement.job_id == job.id)).scalar_one()
        self.assertEqual(stored, "AWAITING_SIGNATURES")

    def test_a_wallets_earnings_are_added_up_from_the_json_payouts(self):
        # The total is read inside the JSON column, which Postgres and SQLite do in different ways.
        from ekido_coordinator import proof_batcher
        from ekido_coordinator.models import Proof, Provider, Wallet

        wallet = Wallet(address="0x" + "ab" * 20, role="provider")
        self.session.add(wallet)
        self.session.flush()
        mine = [Provider(name=f"PG {i}", wallet_id=wallet.id, kind="REAL", price_per_step=Decimal("0.001"), enrolled_key=f"pg-signer-{i}") for i in range(2)]
        self.session.add_all(mine)
        self.session.flush()
        for payouts in ({mine[0].id: 8910}, {mine[0].id: 40, mine[1].id: 50, "someone-else": 7}, {"someone-else": 3_000_000_000}):
            job = jobs.create_job(self.session, spec={"template": "synthetic-linear/v1"}, policy={}, budget=Decimal("1"), deadline_seconds=600)
            self.session.add(Proof(job_id=job.id, terms_hash="a" * 64, verdict_hash="b" * 64, payouts=payouts, payouts_salt="c" * 64))
        self.session.commit()
        got = proof_batcher.earnings_of(self.session, "0x" + "AB" * 20, limit=1)
        self.assertEqual((got["total_paise"], got["complete"], len(got["jobs"])), (9000, False, 1))
        self.assertEqual(sorted(j["earned_paise"] for j in proof_batcher.earnings_of(self.session, wallet.address)["jobs"]), [90, 8910])

    def test_job_keys_table_stores_binary_wrapped_keys_once_per_job(self):
        # A12: the wrapped identity is bytea, a job has at most one key, and a release works through Postgres.
        from sqlalchemy.exc import IntegrityError

        from ekido_core import jobkeys
        from ekido_coordinator import job_keys
        from ekido_coordinator.models import JobKey, Provider, Wallet

        columns = {c["name"]: c for c in inspect(self.connection).get_columns("job_keys")}
        self.assertEqual(set(columns), {"id", "created_at", "job_id", "recipient", "wrapped_identity", "destroyed_at"})
        self.assertTrue(columns["wrapped_identity"]["nullable"])
        job = jobs.create_job(self.session, spec={"template": "synthetic-linear/v1"}, policy={}, budget=Decimal("1"), deadline_seconds=600)
        row = self.session.scalar(select(JobKey).where(JobKey.job_id == job.id))
        self.assertIsInstance(bytes(row.wrapped_identity), bytes)
        identity = job_keys.get_wrapper().unwrap(bytes(row.wrapped_identity), job.id)
        self.assertNotIn(identity.encode(), bytes(row.wrapped_identity))
        with self.session.begin_nested():
            self.session.add(JobKey(job_id=job.id, recipient="age1x", wrapped_identity=b"\x00\x01"))
            with self.assertRaises(IntegrityError):
                self.session.flush()
        wallet = Wallet(address="0x" + "b" * 40, role="provider")
        self.session.add(wallet)
        self.session.flush()
        provider = Provider(name="A", wallet_id=wallet.id, kind="REAL")
        other = Provider(name="B", wallet_id=wallet.id, kind="REAL")
        self.session.add_all([provider, other])
        self.session.flush()
        assignment = jobs.assign(self.session, job, provider.id, {})
        device = jobkeys.create_job_key()
        sealed = job_keys.release_to_device(self.session, job_id=job.id, provider_id=provider.id, fencing_token=assignment.fencing_token, agent_recipient=device.recipient)
        self.assertEqual(jobkeys.decrypt_bytes(sealed, device.identity).decode(), identity)
        with self.assertRaises(job_keys.KeyRefused):
            job_keys.release_to_device(self.session, job_id=job.id, provider_id=other.id, fencing_token=assignment.fencing_token, agent_recipient=device.recipient)

    def test_warnings_inside_stored_events_are_found_by_postgres_itself(self):
        # These searches look inside a JSON column, which SQLite and Postgres do in different ways.
        from datetime import datetime, timedelta, timezone
        from unittest.mock import Mock

        from ekido_coordinator.events import EventBus, record_event
        from ekido_coordinator.models import Provider, Wallet
        from ekido_coordinator.orchestrator import Orchestrator

        def job_with(state, rule, times, hours_left):
            job = jobs.create_job(self.session, spec={"template": "synthetic-linear/v1"}, policy={}, budget=Decimal("1"), deadline_seconds=600)
            job.state, job.deadline = state, datetime.now(timezone.utc) + timedelta(hours=hours_left)
            for _ in range(times):
                record_event(self.session, None, "failure.warning", job.id, {"rule": rule, "detail": "x"})
            self.session.commit()
            return job.id

        wallet = Wallet(address="0x" + "c" * 40, role="provider")
        self.session.add(wallet)
        self.session.flush()
        self.session.add(Provider(name="A", wallet_id=wallet.id, kind="REAL"))
        waiting = job_with("OPEN", "NO_PROVIDER", 1, 1)
        job_with("OPEN", "OTHER", 1, 1)
        stuck = job_with("VALIDATING", "NO_VERIFIER_QUORUM", 3, -10)
        job_with("VALIDATING", "NO_VERIFIER_QUORUM", 2, -10)
        orchestrator = Orchestrator(self.connection, EventBus(), Mock(is_connected=Mock(return_value=True)), Mock())  # a quality gate: without one, ordinary jobs stay in VALIDATING
        orchestrator.start_job = Mock(return_value="ASSIGNED")
        self.assertEqual(orchestrator.retry_waiting(), [waiting])
        with self.assertLogs("ekido_coordinator.orchestrator", level="ERROR"):
            self.assertEqual(orchestrator.end_stuck_checks(6), [stuck])

    def test_a_device_reads_only_the_data_of_its_own_job(self):
        # The rule looks inside the job's JSON.
        from unittest.mock import Mock

        from ekido_coordinator.agent_gateway import AgentGateway
        from ekido_coordinator.models import Provider, Wallet

        wallet = Wallet(address="0x" + "d" * 40, role="provider")
        self.session.add(wallet)
        self.session.flush()
        runner, stranger = Provider(name="A", wallet_id=wallet.id, kind="REAL"), Provider(name="B", wallet_id=wallet.id, kind="REAL")
        self.session.add_all([runner, stranger])
        self.session.flush()
        job = jobs.create_job(self.session, spec={"dataset": {"sha256": "a" * 64}}, policy={}, budget=Decimal("1"), deadline_seconds=600)
        jobs.assign(self.session, job, runner.id, {})
        job.state = "RUNNING"
        self.session.commit()
        gateway = AgentGateway(self.connection, Mock())
        self.assertEqual([gateway.may_read(p, d) for p in (runner.id, stranger.id) for d in ("a" * 64, "b" * 64)], [True, False, False, False])


if __name__ == "__main__":
    unittest.main()
