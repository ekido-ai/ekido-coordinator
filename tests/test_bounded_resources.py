try:
    import wrapper_setup  # noqa: F401
except ImportError:
    from tests import wrapper_setup  # noqa: F401

import io
import runpy
import sys
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sqlalchemy import event, inspect
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ekido_coordinator.main import Settings, create_app, create_engine_for


class Resources(unittest.TestCase):
    def test_pool_defaults_overrides_and_memory_sqlite(self):
        default = Settings(_env_file=None)
        self.assertEqual((default.pool_size, default.max_overflow, default.pool_timeout, default.pool_pre_ping), (5, 10, 30, True))
        settings = Settings(_env_file=None, pool_size=2, max_overflow=1, pool_timeout=7, pool_pre_ping=False)
        with patch("ekido_coordinator.main.create_engine") as create:
            create_engine_for("postgresql://localhost/example", settings)
            create.assert_called_once_with("postgresql://localhost/example", pool_size=2, max_overflow=1, pool_timeout=7, pool_pre_ping=False)
        self.assertIsInstance(create_engine_for("sqlite://").pool, StaticPool)

    def test_a_negative_list_limit_is_not_no_limit(self):
        from decimal import Decimal

        from fastapi.testclient import TestClient
        from sqlalchemy.orm import Session

        from ekido_coordinator import jobs
        app = create_app(Settings(_env_file=None, database_url="sqlite://", demo_mode=True))
        with Session(app.state.engine) as session:
            for _ in range(3):
                jobs.create_job(session, spec={}, policy={}, budget=Decimal("1"), deadline_seconds=600)
            session.commit()
        client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
        self.assertEqual([len(client.get(f"/jobs?limit={n}").json()) for n in (-1, 0, 2, 3)], [1, 1, 2, 3])

    def test_the_longest_wait_for_a_final_check_is_above_zero(self):
        with self.assertRaises(ValueError):
            Settings(_env_file=None, final_evaluation_max_seconds=0)

    def test_index_migration_round_trip(self):
        engine = create_app(Settings(_env_file=None, database_url="sqlite://")).state.engine
        self.addCleanup(engine.dispose)
        path = Path(__file__).resolve().parents[1] / "alembic/versions/0009_query_indexes.py"
        with engine.begin() as conn:
            # Run the actual DDL even in the lightweight test environment without Alembic.
            with patch.dict(sys.modules, {"alembic": Mock(op=Mock(execute=conn.exec_driver_sql))}):
                migration = runpy.run_path(str(path))
            self.assertEqual(migration["down_revision"], "0008")

            def indexes():
                db = inspect(conn)
                return {i["name"]: i["column_names"] for table in db.get_table_names() for i in db.get_indexes(table)}

            before = indexes()
            migration["downgrade"]()
            self.assertEqual(len(before) - len(indexes()), 8)
            migration["upgrade"]()
            self.assertEqual(indexes(), before)

    def test_stream_weights_and_verify_hash(self):
        import hashlib
        import tempfile
        import zipfile
        from ekido_coordinator.model_bundle import write_bundle

        source = io.BytesIO(b"w" * (8 * 1024 * 1024))
        with tempfile.TemporaryFile() as output:
            tracemalloc.start()
            try:
                actual = write_bundle("job", {}, {}, "a" * 64, 1, source, output)
                self.assertLess(tracemalloc.get_traced_memory()[1], 2 * 1024 * 1024)
            finally:
                tracemalloc.stop()
            self.assertEqual(actual, hashlib.sha256(source.getbuffer()).hexdigest())
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.read("trainable.safetensors"), source.getvalue())

    def test_decision_committed_before_wakeup(self):
        try:
            import test_quality_service as quality_tests
        except ImportError:
            from tests import test_quality_service as quality_tests
        from ekido_coordinator.quality_service import EvaluationTask, SavedReports

        settings = Settings(database_url="sqlite://", verifier_addresses=quality_tests.ADDRESSES[0], verifier_quorum=1, _env_file=None)
        app = create_app(settings)
        quality = app.state.gateway.orchestrator.quality
        task = EvaluationTask("task", "job", quality_tests.CHECKPOINT, None, True)
        quality.tasks[task.task_id] = task
        report = quality_tests.report(quality_tests.KEYS[0])
        wake = task.done.set

        def check():
            self.assertFalse(task.done.is_set())
            self.assertEqual(SavedReports(app.state.engine)["job", task.checkpoint_hash], [report])
            wake()

        with patch.object(task.done, "set", check):
            self.assertEqual(quality.submit(task.task_id, report), "PASS")
        self.assertTrue(task.done.is_set())

    def test_no_history_scan_at_startup(self):
        engine = create_engine_for("sqlite://")
        settings = Settings(database_url="sqlite://", verifier_addresses="0x" + "1" * 40, verifier_quorum=1, _env_file=None)
        first = create_app(settings, engine=engine).state.gateway.orchestrator.quality
        first.on_decision("job", "a" * 64, [{"signature": "example"}])
        sql = []
        event.listen(engine, "before_cursor_execute", lambda c, cur, query, *args: sql.append(query))
        quality = create_app(settings, engine=engine).state.gateway.orchestrator.quality
        self.assertFalse(any("FROM quality_decisions" in q for q in sql))
        self.assertEqual(quality.decided_reports["job", "a" * 64], [{"signature": "example"}])

    def test_replay_pages_without_holding_a_connection(self):
        from ekido_coordinator.events import EventBus, replay
        from ekido_coordinator.models import Base, DashboardEventRow
        bus = EventBus()
        queue = bus.subscribe("job")
        for i in range(queue.maxsize + 1):
            bus.publish({"job_id": "job", "id": i})
        self.assertFalse(bus._subscribers)
        engine = create_engine_for("sqlite://")
        Base.metadata.create_all(engine)
        with Session(engine) as session:
            session.add_all(DashboardEventRow(job_id="job", seq=i, event={"id": i}) for i in range(1, 301))
            session.commit()
        sql, active = [], []
        event.listen(engine, "before_cursor_execute", lambda c, cur, query, *args: sql.append(query))
        event.listen(engine, "checkout", lambda *args: active.append(1))
        event.listen(engine, "checkin", lambda *args: active.pop())
        for i, item in enumerate(replay(engine, "job", 10), 11):
            self.assertFalse(active)
            self.assertEqual(i, item["id"])
        self.assertEqual(i, 300)
        self.assertEqual(sum("LIMIT" in q for q in sql), 3)

    def test_rpc_connections(self):
        try:
            import test_proof_batcher as proofs
        except ImportError:
            from tests import test_proof_batcher as proofs
        from ekido_coordinator.chain_index import ChainIndexer
        fixture = proofs.Base()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.add(1)
        fixture.session.close()
        active = []
        event.listen(fixture.engine, "checkout", lambda *args: active.append(1))
        event.listen(fixture.engine, "checkin", lambda *args: active.pop())

        def call(method, params):
            self.assertFalse(active)
            return "0x20" if method == "eth_blockNumber" else []

        ChainIndexer(fixture.engine, Mock(call=call), [], 0).sync_once()



try:
    import test_orchestrator as orchestration
except ImportError:
    from tests import test_orchestrator as orchestration


class Waiting(orchestration.Fixture):
    def test_placement_handover_and_final_wait(self):
        active, calls = [], []
        event.listen(self.engine, "checkout", lambda *args: active.append(1))
        event.listen(self.engine, "checkin", lambda *args: active.pop())

        def watch(name, fn):
            def wrapped(*args, **kwargs):
                calls.append((name, len(active)))
                return fn(*args, **kwargs)
            return wrapped

        for name in ("probe", "start_run", "stop_run"):
            setattr(self.net, name, watch(name, getattr(self.net, name)))
        self.orch.on_job_started = watch("chain", lambda job_id: None)
        self.quality.evaluate = watch("quality", self.quality.evaluate)
        self.started_job()
        first = self.checkpoint(100, "0x" + "a" * 40)
        self.orch.on_failure(self.job_id, provider_id=self.a, cause="OOM", fencing_token=self.job().fencing_token)
        token = self.job().fencing_token
        self.orch.on_run_started(self.job_id, token)
        self.checkpoint(300, "0x" + "b" * 40, first.manifest_hash)
        self.orch.on_run_finished(self.job_id, token)
        self.assertEqual([final for _, _, final in self.quality.calls], [False, True])
        self.assertEqual({name for name, _ in calls}, {"probe", "start_run", "stop_run", "chain", "quality"})
        self.assertEqual([active for name, active in calls if name == "quality"], [0, 0])

    def test_lists_skip_manifests_and_batch_provider_queries(self):
        from fastapi.testclient import TestClient
        client = TestClient(create_app(Settings(_env_file=None, database_url="sqlite://"), engine=self.engine), base_url="http://localhost", client=("127.0.0.1", 1234))
        sql = []
        event.listen(self.engine, "before_cursor_execute", lambda c, cur, query, *args: sql.append(query))
        self.assertEqual(len(client.get("/providers").json()), 3)
        self.assertEqual(len(sql), 2)
        sql.clear()
        self.assertEqual(client.get(f"/jobs/{self.job_id}/checkpoints").json(), [])
        self.assertNotIn("checkpoints.manifest,", " ".join(sql))
        self.assertNotIn("jobs.spec", " ".join(sql))

    def test_model_disk_space_and_s3_integrity(self):
        import hashlib
        import tempfile
        from fastapi.testclient import TestClient
        from ekido_coordinator.models import Checkpoint

        weights = b"abcde"
        digest = hashlib.sha256(weights).hexdigest()
        manifest = {"files": {"trainable.safetensors": {"sha256": digest, "bytes": len(weights)}}}
        with Session(self.engine) as session:
            session.add(Checkpoint(job_id=self.job_id, manifest_hash="a" * 64, logical_step=1, fencing_token=1, state="ACCEPTED", manifest=manifest))
            session.commit()
        with tempfile.TemporaryDirectory() as directory, patch("ekido_coordinator.main.S3Blobs") as s3:
            settings = Settings(_env_file=None, database_url="sqlite://", artifact_dir=directory, artifact_s3_bucket="fake")
            app = create_app(settings, engine=self.engine)
            client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 1234))
            url = f"/jobs/{self.job_id}/model"
            blobs = s3.return_value
            blobs.size_of.return_value = len(weights)
            with patch("ekido_coordinator.main.shutil.disk_usage", return_value=Mock(free=9)):
                self.assertEqual(client.get(url).status_code, 503)
                blobs.open.assert_not_called()
            blobs.open.return_value = io.BytesIO(b"wrong")
            self.assertEqual(client.get(url).status_code, 500)
            self.assertTrue(blobs.open.return_value.closed)
            blobs.open.return_value = io.BytesIO(weights)
            with patch("ekido_coordinator.main.shutil.disk_usage", return_value=Mock(free=10)):
                self.assertEqual(client.get(url).status_code, 200)
            path = app.state.store.path_for(digest)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(weights)
            with patch("ekido_coordinator.main.shutil.disk_usage", return_value=Mock(free=9)):
                self.assertEqual(client.get(url).status_code, 503)

    def test_restart_rebuilds_same_settlement_from_saved_reports(self):
        from ekido_coordinator.models import Checkpoint, Job
        from ekido_coordinator.settlement_service import SettlementService

        address = "0x" + "a" * 40
        settings = Settings(_env_file=None, database_url="sqlite://", verifier_addresses=address, verifier_quorum=1)
        with Session(self.engine) as session:
            session.get(Job, self.job_id).state = "COMPLETED"
            for i in (1, 2):
                session.add(Checkpoint(job_id=self.job_id, manifest_hash=str(i) * 64, parent_hash="1" * 64 if i == 2 else None,
                                       logical_step=i * 150, fencing_token=1, state="ACCEPTED", manifest={"step": i}, signer=address))
            session.commit()

        def restart():
            quality = create_app(settings, engine=self.engine).state.gateway.orchestrator.quality
            return SettlementService(self.engine, None, Mock(), 31337, "0x" + "2" * 40, {address}, 1, quality)

        first = restart()
        for i in (1, 2):
            first.quality.on_decision(self.job_id, str(i) * 64, [{"verdict": "PASS", "is_final": i == 2}])
        with patch("ekido_coordinator.settlement_service.time.time", return_value=1800000000):
            verdict = first.propose(self.job_id)
            second = restart()
            self.assertEqual(second.propose(self.job_id), verdict)
        inputs = second.tasks[self.job_id].inputs
        self.assertEqual(inputs, first.tasks[self.job_id].inputs)
        self.assertTrue(inputs["reports"][0]["is_final"])
        self.assertIn("1" * 64, inputs["payout_evidence"]["handover_reports"])
