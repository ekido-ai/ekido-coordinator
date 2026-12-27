try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import threading
import unittest
from unittest.mock import patch

from eth_account import Account

from ekido_core.signing import sign_document
from ekido_coordinator.quality_service import EvaluationStopped, EvaluationTask, QualityTimeout, QuorumQuality, quorum_decision

KEYS = ["0x" + c * 64 for c in "123"]
ADDRESSES = [Account.from_key(k).address for k in KEYS]
OUTSIDER = "0x" + "9" * 64
CHECKPOINT = "a" * 64


def report(key, verdict="PASS", checkpoint=CHECKPOINT):
    body = {"job_id": "job", "reference_checkpoint_hash": None, "is_final": True, "checkpoint_hash": checkpoint, "verdict": verdict, "signer": Account.from_key(key).address, "device": "cpu"}
    _, body["signature"] = sign_document(body, key)
    return body


def service(quorum=2, timeout=5.0):
    return QuorumQuality(set(ADDRESSES), quorum, timeout)


class Decision(unittest.TestCase):
    allowed = {a.lower() for a in ADDRESSES}

    def test_needs_quorum(self):
        self.assertIsNone(quorum_decision([report(KEYS[0])], CHECKPOINT, 2, self.allowed))
        self.assertEqual(quorum_decision([report(KEYS[0]), report(KEYS[1])], CHECKPOINT, 2, self.allowed), "PASS")

    def test_one_verifier_cannot_count_twice(self):
        self.assertIsNone(quorum_decision([report(KEYS[0]), report(KEYS[0])], CHECKPOINT, 2, self.allowed))

    def test_outsider_does_not_count(self):
        self.assertIsNone(quorum_decision([report(KEYS[0]), report(OUTSIDER)], CHECKPOINT, 2, self.allowed))

    def test_tampered_report_does_not_count(self):
        forged = report(KEYS[1], "FAIL")
        forged["verdict"] = "PASS"
        self.assertIsNone(quorum_decision([report(KEYS[0]), forged], CHECKPOINT, 2, self.allowed))

    def test_other_checkpoint_does_not_count(self):
        self.assertIsNone(quorum_decision([report(KEYS[0]), report(KEYS[1], checkpoint="b" * 64)], CHECKPOINT, 2, self.allowed))


class FinalWait(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.waits = []
        self.svc = QuorumQuality(set(ADDRESSES), 2, 300, 1800)
        self.clock = patch("ekido_coordinator.quality_service.monotonic", side_effect=lambda: self.now)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def evaluate(self, steps, final=True):
        def create(*args):
            task = EvaluationTask(*args)

            def wait(seconds):
                self.assertFalse(self.svc.lock.locked())
                self.assertGreater(seconds, 0)
                self.waits.append(seconds)
                end = self.now + seconds
                steps.pop(0)(task.task_id)
                if not task.done.is_set():
                    self.now = end
                return task.done.is_set()

            task.done.wait = wait
            return task

        with patch("ekido_coordinator.quality_service.EvaluationTask", create):
            return self.svc.evaluate("job", CHECKPOINT, None, is_final=final)

    def progress(self, task, index, done, at, total=100):
        self.now = at
        self.svc.claim(ADDRESSES[index])
        self.assertTrue(self.svc.record_progress(task, ADDRESSES[index], done, total))

    def test_two_speeds_then_one_report_and_a_slow_verifier(self):
        for verdict in ("PASS", "FAIL"):
            self.now = 0
            self.waits.clear()

            def first(task):
                self.progress(task, 0, 80, 1400)
                self.progress(task, 1, 20, 1700)
                self.assertIsNone(self.svc.claim(ADDRESSES[0]))

            def faster(task):
                self.svc.submit(task, report(KEYS[0], verdict))
                self.progress(task, 1, 40, 1950)

            def slower(task):
                self.progress(task, 1, 75, 2500)

            def finish(task):
                self.now = 2820
                self.svc.submit(task, report(KEYS[1], verdict))

            self.assertEqual(self.evaluate([first, faster, slower, finish]), verdict)
            self.assertEqual(self.waits, [1800, 200, 550, 550])

    def test_repeats_reset_totals_and_zero_do_not_buy_time(self):
        def first(task):
            self.progress(task, 0, 12, 1300)
            self.progress(task, 1, 11, 1600)
            self.progress(task, 2, 0, 1700)

        def repeat(task):
            self.progress(task, 0, 1, 1810, 50)
            self.progress(task, 0, 12, 1899, 50)

        with self.assertRaises(QualityTimeout):
            self.evaluate([first, repeat])
        self.assertEqual(self.waits, [1800, 100])
        self.assertFalse(self.svc.decided_reports)

    def test_hard_limit_even_with_fresh_progress(self):
        self.svc = QuorumQuality(set(ADDRESSES), 1, 300, 1800, 1900)
        def late(task):
            self.progress(task, 0, 99, 1899)
            self.now = 1900
            self.assertIsNone(self.svc.submit(task, report(KEYS[0])))

        with self.assertRaises(QualityTimeout):
            self.evaluate([lambda t: self.progress(t, 0, 1, 1799), late])
        self.assertEqual(self.waits, [1800, 100])
        self.assertFalse(self.svc.tasks)
        self.assertEqual(QuorumQuality(set(ADDRESSES), 1, 300, 1800, 1).final_max, 1800)

    def test_a_split_vote_cannot_be_added_together(self):
        self.svc = QuorumQuality(set(ADDRESSES), 3, 300, 1800)
        def split(task):
            self.svc.submit(task, report(KEYS[0]))
            self.svc.submit(task, report(KEYS[1], "FAIL"))
            self.progress(task, 2, 1, 1799)

        with self.assertRaises(QualityTimeout):
            self.evaluate([split])
        self.assertEqual(self.waits, [1800])

    def test_a_split_during_the_extension_wakes_the_waiter(self):
        def first(task):
            self.svc.submit(task, report(KEYS[0]))
            self.progress(task, 1, 10, 1700)

        def split(task):
            self.now = 1810
            self.svc.submit(task, report(KEYS[1], "FAIL"))

        with self.assertRaises(QualityTimeout):
            self.evaluate([first, split])
        self.assertEqual(self.now, 1810)
        self.assertFalse(self.svc.decided_reports)

    def test_non_final_wait_is_fixed(self):
        self.svc = service(quorum=1, timeout=300)
        with self.assertRaises(QualityTimeout):
            self.evaluate([lambda t: self.progress(t, 0, 1, 299)], final=False)
        self.assertEqual(self.waits, [300])

    def test_shutdown_is_not_a_vote_or_timeout(self):
        with self.assertRaises(EvaluationStopped):
            self.evaluate([lambda t: self.svc.stop_final_checks()])
        self.assertFalse(self.svc.tasks)
        self.assertFalse(self.svc.decided_reports)


class Flow(unittest.TestCase):
    def run_evaluation(self, svc):
        result = {}

        def target():
            try:
                result["verdict"] = svc.evaluate("job", CHECKPOINT, None, is_final=True)
            except QualityTimeout as exc:
                result["error"] = exc

        thread = threading.Thread(target=target)
        thread.start()
        while not svc.tasks and thread.is_alive():
            pass
        return thread, result

    def test_two_verifiers_decide(self):
        svc = service()
        thread, result = self.run_evaluation(svc)
        for key, address in zip(KEYS[:2], ADDRESSES[:2]):
            task = svc.claim(address)
            self.assertEqual(task["checkpoint_hash"], CHECKPOINT)
            svc.submit(task["task_id"], report(key))
        thread.join(5)
        self.assertEqual(result["verdict"], "PASS")

    def test_verifiers_can_disagree_and_third_breaks_the_tie(self):
        svc = service()
        thread, result = self.run_evaluation(svc)
        for key, address, verdict in zip(KEYS, ADDRESSES, ("PASS", "FAIL", "FAIL")):
            svc.submit(svc.claim(address)["task_id"], report(key, verdict))
        thread.join(5)
        self.assertEqual(result["verdict"], "FAIL")

    def test_missing_verifiers_never_become_a_pass(self):
        svc = service(timeout=0.2)
        thread, result = self.run_evaluation(svc)
        thread.join(5)
        self.assertIsInstance(result.get("error"), QualityTimeout)
        self.assertNotIn("verdict", result)

    def test_unloadable_checkpoint_counts_as_failure(self):
        svc = service()
        thread, result = self.run_evaluation(svc)
        for key, address in zip(KEYS[:2], ADDRESSES[:2]):
            svc.submit(svc.claim(address)["task_id"], report(key, "FAIL", checkpoint="0" * 64))
        thread.join(5)
        self.assertEqual(result["verdict"], "FAIL")

    def test_zero_hash_cannot_vote_pass(self):
        svc = service(timeout=0.3)
        thread, result = self.run_evaluation(svc)
        for key, address in zip(KEYS[:2], ADDRESSES[:2]):
            svc.submit(svc.claim(address)["task_id"], report(key, "PASS", checkpoint="0" * 64))
        thread.join(5)
        self.assertIsInstance(result.get("error"), QualityTimeout)

    def test_outsider_cannot_claim_or_submit(self):
        svc = service()
        thread, _ = self.run_evaluation(svc)
        with self.assertRaises(PermissionError):
            svc.claim(Account.from_key(OUTSIDER).address)
        task_id = next(iter(svc.tasks))
        with self.assertRaises(PermissionError):
            svc.submit(task_id, report(OUTSIDER))
        forged = report(KEYS[0])
        forged["verdict"] = "FAIL"
        with self.assertRaises(PermissionError):
            svc.submit(task_id, forged)
        for key in KEYS[:2]:
            svc.submit(task_id, report(key))
        thread.join(5)

    def test_report_for_wrong_checkpoint_refused(self):
        svc = service()
        thread, _ = self.run_evaluation(svc)
        task_id = next(iter(svc.tasks))
        with self.assertRaises(ValueError):
            svc.submit(task_id, report(KEYS[0], checkpoint="b" * 64))
        svc.submit(task_id, report(KEYS[0]))
        svc.submit(task_id, report(KEYS[1]))
        thread.join(5)

    def test_wrong_context_and_duplicate_vote_are_refused(self):
        svc = service()
        thread, _ = self.run_evaluation(svc)
        task_id = next(iter(svc.tasks))
        wrong = report(KEYS[0])
        wrong["job_id"] = "other"
        _, wrong["signature"] = sign_document(wrong, KEYS[0])
        with self.assertRaises(ValueError):
            svc.submit(task_id, wrong)
        svc.submit(task_id, report(KEYS[0]))
        with self.assertRaises(ValueError):
            svc.submit(task_id, report(KEYS[0]))
        svc.submit(task_id, report(KEYS[1]))
        thread.join(5)

    def test_persistence_failure_never_publishes_decision(self):
        svc = service()
        thread, result = self.run_evaluation(svc)
        task_id = next(iter(svc.tasks))
        svc.submit(task_id, report(KEYS[0]))
        def fail(*_args):
            raise OSError("database unavailable")
        svc.on_decision = fail
        with self.assertRaises(OSError):
            svc.submit(task_id, report(KEYS[1]))
        self.assertFalse(svc.tasks[task_id].done.is_set())
        self.assertNotIn(("job", CHECKPOINT), svc.decided_reports)
        svc.on_decision = None
        svc.submit(task_id, report(KEYS[1]))
        thread.join(5)
        self.assertEqual(result["verdict"], "PASS")

    def test_unfinished_claim_expires_but_submitted_report_is_not_reclaimed(self):
        svc = service()
        thread, _ = self.run_evaluation(svc)
        with patch("ekido_coordinator.quality_service.monotonic", return_value=100):
            first = svc.claim(ADDRESSES[0])
            self.assertIsNone(svc.claim(ADDRESSES[0]))
        with patch("ekido_coordinator.quality_service.monotonic", return_value=280):
            self.assertEqual(svc.claim(ADDRESSES[0]), first)
            svc.submit(first["task_id"], report(KEYS[0]))
        with patch("ekido_coordinator.quality_service.monotonic", return_value=1000):
            self.assertIsNone(svc.claim(ADDRESSES[0]))
        svc.submit(first["task_id"], report(KEYS[1]))
        thread.join(5)

    def test_verifier_gets_each_task_once(self):
        svc = service()
        thread, _ = self.run_evaluation(svc)
        self.assertIsNotNone(svc.claim(ADDRESSES[0]))
        self.assertIsNone(svc.claim(ADDRESSES[0]))
        task_id = next(iter(svc.tasks))
        svc.submit(task_id, report(KEYS[0]))
        svc.submit(task_id, report(KEYS[1]))
        thread.join(5)

    def test_late_report_changes_nothing(self):
        svc = service()
        thread, result = self.run_evaluation(svc)
        task_id = next(iter(svc.tasks))
        svc.submit(task_id, report(KEYS[0]))
        svc.submit(task_id, report(KEYS[1]))
        thread.join(5)
        self.assertIsNone(svc.submit(task_id, report(KEYS[2], "FAIL")))
        self.assertEqual(result["verdict"], "PASS")

    def test_invalid_quorum_refused(self):
        for bad in (0, 4):
            with self.assertRaises(ValueError):
                QuorumQuality(set(ADDRESSES), bad)


if __name__ == "__main__":
    unittest.main()
