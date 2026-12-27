"""A job whose final check cannot succeed is shown to the operator and, if switched on, ended with a refund (ekido-internal#191)."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import unittest
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

try:
    from test_orchestrator import Fixture
except ImportError:
    from tests.test_orchestrator import Fixture

from ekido_coordinator.events import record_event
from ekido_coordinator.models import Job


class StuckFinalCheck(Fixture):
    def make_stuck(self, askings=3, hours_overdue=10, state="VALIDATING"):
        with Session(self.engine) as session:
            job = session.get(Job, self.job_id)
            job.state = state
            job.deadline = datetime.now(timezone.utc) - timedelta(hours=hours_overdue)
            for _ in range(askings):
                record_event(session, self.bus, "failure.warning", self.job_id, {"rule": "NO_VERIFIER_QUORUM", "detail": "no quorum"})
            session.commit()
        self.finished = []
        self.orch.on_job_finished = self.finished.append

    def test_it_is_ended_and_the_money_side_is_told_when_switched_on(self):
        self.make_stuck()
        with self.assertLogs("ekido_coordinator.orchestrator", level="ERROR") as logs:
            self.assertEqual(self.orch.end_stuck_checks(6), [self.job_id])
        self.assertIn(self.job_id, "".join(logs.output))
        self.assertEqual((self.state(), self.finished), ("FAILED", [self.job_id]))
        moves = [e["data"] for e in self.events("job.state_changed") if e["data"].get("to") == "FAILED"]
        self.assertEqual(moves, [{"from": "VALIDATING", "to": "FAILED", "reason": "the final check could not be completed"}])  # on the timeline
        self.assertEqual(self.orch.end_stuck_checks(6), [])
        self.assertEqual(self.orch.on_final_verdict(self.job_id, "a" * 64, "PASS"), "FAILED")  # a late verdict changes nothing

    def test_off_by_default_it_is_only_reported_once(self):
        self.make_stuck()
        with self.assertLogs("ekido_coordinator.orchestrator", level="ERROR") as logs:
            self.assertEqual(self.orch.end_stuck_checks(0), [])
            self.assertEqual(self.orch.end_stuck_checks(0), [])
        self.assertEqual(len(logs.output), 1)
        self.assertEqual((self.state(), self.finished), ("VALIDATING", []))

    def test_old_timeouts_do_not_end_an_active_asking(self):
        self.make_stuck()
        self.orch._evaluating.add(self.job_id)
        self.assertEqual(self.orch.end_stuck_checks(6), [])
        self.assertEqual(self.state(), "VALIDATING")

    def test_what_is_left_alone(self):
        cases = {"inside the deadline": dict(hours_overdue=-1), "too few askings": dict(askings=2),
                 "not overdue enough": dict(hours_overdue=2), "not being checked": dict(state="RUNNING")}
        for name, case in cases.items():
            with self.subTest(name):
                self.setUp()
                self.make_stuck(**case)
                self.assertEqual(self.orch.end_stuck_checks(6), [])
                self.assertEqual(self.finished, [])
                self.assertNotEqual(self.state(), "FAILED")


# The fixture module's own tests run there, not here.
del Fixture

if __name__ == "__main__":
    unittest.main()
