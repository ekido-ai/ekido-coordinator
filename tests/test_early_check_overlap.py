"""A replacement that finishes training while its early check still runs. Found by the end-to-end tests on a fast machine: both verifiers
refused the payout for ever ("final reference does not match the last verified handover"), so nobody was paid or refunded."""

import threading
import unittest

from ekido_core.job_states import JobState
from tests.sqlite_tmp import temp_sqlite_engine
from tests.test_orchestrator import Fixture


class SlowEarlyCheck:
    """Answers at once, except the early check, once `hold` is set: that one waits until the test releases it."""

    def __init__(self):
        self.early_asked, self.release, self.early_answer = threading.Event(), threading.Event(), "PASS"
        self.hold, self.finals = False, []

    def evaluate(self, job_id, checkpoint_hash, reference_hash, *, is_final):
        if is_final:
            self.finals.append(reference_hash)
            return "PASS"
        if not self.hold:
            return "PASS"  # the check of the last checkpoint before the handover
        self.early_asked.set()
        assert self.release.wait(20), "the test never answered the early check"
        return self.early_answer


class EarlyCheckOverlapsFinal(Fixture):
    def make_engine(self):
        return temp_sqlite_engine(self)

    def setUp(self):
        super().setUp()
        self.orch.quality = self.quality = SlowEarlyCheck()

    def finish_while_the_early_check_runs(self, answer):
        """Two threads use the database here, as in the real service. Returns what the final check answered."""
        self.started_job()
        first = self.checkpoint(25, "0x" + "a" * 40)
        self.orch.on_failure(self.job_id, provider_id=self.a, cause="KILL_CONTAINER", last_step=25)
        self.orch.on_run_started(self.job_id, self.job().fencing_token)
        total = self.job().spec["total_logical_steps"]
        early = self.checkpoint(total - 25, "0x" + "b" * 40, first.manifest_hash)
        self.quality.early_answer, self.quality.hold = answer, True
        token = self.job().fencing_token
        thread = self.orch.check_probation(self.job_id, early, token)
        self.assertIsNotNone(thread)
        self.assertTrue(self.quality.early_asked.wait(5))
        self.checkpoint(total, "0x" + "b" * 40, early.manifest_hash)
        result = []
        final = threading.Thread(target=lambda: result.append(self.orch.on_run_finished(self.job_id, token)), daemon=True)
        final.start()
        final.join(0.5)  # long enough for the old code to ask the final check with the wrong reference
        asked_too_early = list(self.quality.finals)
        self.quality.release.set()
        thread.join(10)
        final.join(10)
        self.assertFalse(final.is_alive())
        self.assertEqual(asked_too_early, [], "the final check must wait for the early one")
        return early, result

    def test_the_final_check_compares_with_the_checkpoint_the_early_check_accepted(self):
        early, result = self.finish_while_the_early_check_runs("PASS")
        self.assertEqual(self.quality.finals, [early.manifest_hash])
        self.assertEqual(result, [JobState.COMPLETED.value])

    def test_a_failed_early_check_stops_the_final_one(self):
        self.finish_while_the_early_check_runs("FAIL")
        self.assertEqual(self.quality.finals, [], "a rejected worker's result must not be judged for payment")
        self.assertNotEqual(self.state(), JobState.COMPLETED.value)


del Fixture  # its own tests run in test_orchestrator

if __name__ == "__main__":
    unittest.main()
