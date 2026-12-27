try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import unittest
from decimal import Decimal

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ekido_coordinator import jobs
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.models import Checkpoint, QualityDecision


class QualityPersistence(unittest.TestCase):
    def test_signed_decision_restored_on_coordinator_restart(self):
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        self.addCleanup(engine.dispose)
        settings = Settings(database_url="sqlite://", demo_mode=True, verifier_addresses="0x" + "1" * 40, verifier_quorum=1, _env_file=None)
        app = create_app(settings, engine=engine)
        quality = app.state.gateway.orchestrator.quality
        reports = [{"signer": "0x" + "1" * 40, "signature": "example"}]
        quality.on_decision("job", "a" * 64, reports)
        with Session(engine) as session:
            self.assertEqual(session.scalar(select(QualityDecision)).reports, reports)
        restarted = create_app(settings, engine=engine)
        self.assertEqual(restarted.state.gateway.orchestrator.quality.decided_reports[("job", "a" * 64)], reports)

    def test_a_passed_early_check_counts_after_a_restart_in_the_middle(self):
        """The decision was saved, then the service stopped before the checkpoint was marked. Without the mark no payout can be signed."""
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        self.addCleanup(engine.dispose)
        settings = Settings(database_url="sqlite://", demo_mode=True, verifier_addresses="0x" + "1" * 40, verifier_quorum=1, _env_file=None)
        create_app(settings, engine=engine)
        cases = {"1" * 64: ("VERIFIED", "PASS", False, "ACCEPTED"), "2" * 64: ("VERIFIED", "FAIL", False, "VERIFIED"),
                 "3" * 64: ("REJECTED", "PASS", False, "REJECTED"), "4" * 64: ("VERIFIED", "PASS", True, "VERIFIED")}  # state, verdict, final, state after
        with Session(engine) as session:
            job = jobs.create_job(session, spec={}, policy={}, budget=Decimal("1"), deadline_seconds=600)
            for step, (digest, (state, verdict, final, _)) in enumerate(cases.items()):
                session.add(Checkpoint(job_id=job.id, manifest_hash=digest, logical_step=step + 1, fencing_token=1, state=state, manifest={}))
                session.add(QualityDecision(job_id=job.id, checkpoint_hash=digest, reports=[{"verdict": verdict, "is_final": final}]))
            session.commit()
        create_app(settings, engine=engine)
        with Session(engine) as session:
            after = dict(session.execute(select(Checkpoint.manifest_hash, Checkpoint.state)).all())
        self.assertEqual(after, {digest: case[3] for digest, case in cases.items()})
