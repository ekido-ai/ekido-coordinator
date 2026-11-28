"""A job whose final check never gets a quorum must not hold up the retries of the others."""

import threading
import unittest

from ekido_coordinator.orchestrator import Orchestrator


class Stub:
    retry_final_checks = Orchestrator.retry_final_checks

    def __init__(self):
        self.release = threading.Event()
        self.asked: list[str] = []
        self.second_asked = threading.Event()

    def pending_evaluations(self):
        return ["stuck-job", "good-job"]

    def evaluate_final(self, job_id):
        self.asked.append(job_id)
        if job_id == "stuck-job":
            self.release.wait(10)  # no quorum: blocks until the timeout
        else:
            self.second_asked.set()


class RetryFinalChecks(unittest.TestCase):
    def test_a_job_with_no_quorum_does_not_hold_up_the_next_one(self):
        stub = Stub()
        threads = stub.retry_final_checks()
        try:
            self.assertTrue(stub.second_asked.wait(2), "the second job was not asked while the first one was waiting")
            self.assertTrue(threads[0].is_alive())
        finally:
            stub.release.set()
            for thread in threads:
                thread.join(5)

    def test_one_failing_retry_is_logged_and_the_others_still_run(self):
        stub = Stub()
        stub.release.set()

        def evaluate(job_id):
            if job_id == "stuck-job":
                raise RuntimeError("boom")
            stub.second_asked.set()

        stub.evaluate_final = evaluate
        with self.assertLogs("ekido_coordinator.orchestrator", level="ERROR"):
            for thread in stub.retry_final_checks():
                thread.join(5)
        self.assertTrue(stub.second_asked.is_set())


if __name__ == "__main__":
    unittest.main()
