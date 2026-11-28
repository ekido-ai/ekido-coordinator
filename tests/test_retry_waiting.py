"""A job activated while no provider could take it starts when one connects (found on staging, ekido-internal#180)."""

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

from ekido_coordinator.models import Job


class RetryWaiting(Fixture):
    def activate_with_nobody_online(self):
        self.net.connected = set()
        self.assertEqual(self.orch.start_job(self.job_id), "OPEN")

    def test_the_job_starts_when_a_provider_connects(self):
        self.activate_with_nobody_online()
        self.assertEqual(self.orch.retry_waiting(), [])
        self.net.connected = {self.a}
        self.assertEqual(self.orch.retry_waiting(), [self.job_id])
        self.assertEqual(self.state(), "ASSIGNED")
        self.assertEqual([provider for provider, _ in self.net.started], [self.a])
        self.assertEqual(self.orch.retry_waiting(), [])
        self.assertEqual(len(self.net.started), 1)

    def test_a_job_that_was_never_activated_is_left_alone(self):
        self.assertEqual(self.orch.retry_waiting(), [])
        self.assertEqual((self.state(), self.net.started), ("OPEN", []))

    def test_nothing_new_means_no_repeated_refusals(self):
        self.activate_with_nobody_online()
        self.net.connected = {self.c}  # too small for even one example
        self.orch.retry_waiting()
        recorded = len(self.events())
        for _ in range(3):
            self.assertEqual(self.orch.retry_waiting(), [])
        self.assertEqual(len(self.events()), recorded)

    def test_a_provider_that_comes_back_is_tried_again(self):
        self.activate_with_nobody_online()
        self.net.connected = {self.a}
        self.net.fail_start = set()
        self.net.speed = 10.0
        self.orch._seen_online[self.job_id] = {self.a}  # seen before, then dropped
        self.net.connected = set()
        self.orch.retry_waiting()
        self.net.connected = {self.a}
        self.assertEqual(self.orch.retry_waiting(), [self.job_id])

    def test_a_job_past_its_deadline_is_not_started(self):
        self.activate_with_nobody_online()
        with Session(self.engine) as session:
            session.get(Job, self.job_id).deadline = datetime.now(timezone.utc) - timedelta(minutes=1)
            session.commit()
        self.net.connected = {self.a}
        self.assertEqual(self.orch.retry_waiting(), [])
        self.assertEqual(self.state(), "OPEN")

    def test_a_job_being_placed_is_not_placed_twice(self):
        inner = []
        probe = self.net.probe

        def probe_while_another_call_arrives(provider_id, config):
            if not inner:
                inner.append(self.orch.start_job(self.job_id))
            return probe(provider_id, config)

        self.net.probe = probe_while_another_call_arrives
        self.assertEqual(self.orch.start_job(self.job_id), "ASSIGNED")
        self.assertEqual((inner, len(self.net.started)), (["OPEN"], 1))


# The fixture module's own tests run there, not here.
del Fixture

if __name__ == "__main__":
    unittest.main()
