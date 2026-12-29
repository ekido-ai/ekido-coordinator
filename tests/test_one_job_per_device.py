"""A device runs one job. A second job must wait for it or go elsewhere: starting it there would stop the first customer's run."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import unittest
from decimal import Decimal
from unittest import mock

from sqlalchemy.orm import Session

try:
    from test_orchestrator import POLICY, SPEC, Fixture
except ImportError:
    from tests.test_orchestrator import POLICY, SPEC, Fixture

from ekido_coordinator import jobs
from ekido_coordinator.models import Job


class OneJobPerDevice(Fixture):
    def setUp(self):
        super().setUp()
        with Session(self.engine) as session:
            job = jobs.create_job(session, spec=dict(SPEC, seed=2), policy=POLICY, budget=Decimal("5"), deadline_seconds=3600)
            self.second = job.id
            session.commit()

    def state_of(self, job_id):
        with Session(self.engine) as session:
            return session.get(Job, job_id).state

    def on_devices(self):
        return [(provider, config["job_id"]) for provider, config in self.net.started]

    def test_the_second_job_goes_to_the_free_device(self):
        self.started_job()
        first = self.net.started[0][0]
        self.orch.start_job(self.second)
        self.assertEqual(self.state_of(self.second), "ASSIGNED")
        self.assertEqual({first, self.net.started[1][0]}, {self.a, self.b})

    def test_with_one_device_the_second_job_waits_and_starts_when_the_first_ends(self):
        self.net.connected = {self.a}
        self.started_job()
        self.assertEqual(self.orch.start_job(self.second), "OPEN")
        self.assertEqual(self.orch.retry_waiting(), [])
        self.assertEqual(self.on_devices(), [(self.a, self.job_id)])
        with Session(self.engine) as session:  # the first job leaves the device
            session.get(Job, self.job_id).state = "VALIDATING"
            session.commit()
        self.assertEqual(self.orch.retry_waiting(), [self.second])
        self.assertEqual(self.on_devices(), [(self.a, self.job_id), (self.a, self.second)])

    def test_a_busy_device_is_not_measured_either(self):
        """A probe trains a few steps, so it would take memory from the run that is under way."""
        self.net.connected = {self.a}
        self.started_job()
        self.net.probe = lambda *_: self.fail("probed a busy device")
        self.assertEqual(self.orch.start_job(self.second), "OPEN")
        self.assertEqual({r["code"] for r in self.orch.qualify_providers(SPEC) if r["provider_id"] == self.a}, {"BUSY"})

    def test_a_recovery_does_not_take_over_a_busy_device(self):
        self.started_job()
        self.orch.start_job(self.second)
        lost, kept = self.net.started[0][0], self.net.started[1][0]
        self.orch.on_failure(self.job_id, provider_id=lost, cause="DISCONNECT", fencing_token=self.job().fencing_token)
        self.assertNotIn((kept, self.job_id), self.on_devices())
        self.assertEqual(self.state_of(self.second), "ASSIGNED")

    def test_two_jobs_placed_at_the_same_moment_do_not_get_the_same_device(self):
        self.net.connected = {self.a}
        probe, inner = self.net.probe, []

        def probe_while_the_other_is_placed(provider_id, config):
            if not inner:
                inner.append(None)
                inner[0] = self.orch.start_job(self.second)
            return probe(provider_id, config)

        self.net.probe = probe_while_the_other_is_placed
        self.assertEqual((self.orch.start_job(self.job_id), inner), ("OPEN", ["ASSIGNED"]))
        self.assertEqual(self.on_devices(), [(self.a, self.second)])

    def test_a_start_that_fails_does_not_keep_the_device(self):
        self.net.connected = {self.a}

        def refuses(_job_id):
            raise RuntimeError("the chain did not answer")

        self.orch.on_job_started = refuses
        with self.assertRaises(RuntimeError):
            self.orch.start_job(self.job_id)
        self.orch.on_job_started = None
        self.assertEqual(self.orch.start_job(self.second), "ASSIGNED")

    def test_a_recovery_that_breaks_does_not_keep_the_device(self):
        self.started_job()
        with mock.patch("ekido_coordinator.orchestrator.build_adaptation_manifest", side_effect=RuntimeError("broken")):
            with self.assertRaises(RuntimeError):
                self.orch.on_failure(self.job_id, provider_id=self.net.started[0][0], cause="OOM", fencing_token=self.job().fencing_token)
        self.assertEqual(self.orch._held, {})


del Fixture  # its own tests run in their own module

if __name__ == "__main__":
    unittest.main()
