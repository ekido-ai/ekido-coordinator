"""Exercise the real claim queue, training reservations, timeout sweep and settlement callback."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from eth_account import Account
from sqlalchemy.orm import Session

try:
    from test_orchestrator import Fixture
except ImportError:
    from tests.test_orchestrator import Fixture

from ekido_core.signing import sign_document
from ekido_coordinator.models import GpuHardware, Job, Provider
from ekido_coordinator.orchestrator import LARGE_MODEL, NO_CHECK_DEVICE
from ekido_coordinator.quality_service import EvaluationTask, QuorumQuality

KEY = "0x" + "1" * 64
SIGNER = Account.from_key(KEY).address


class ProviderChecks(Fixture):
    def prepare(self, model=LARGE_MODEL):
        self.started_job()
        self.checkpoint(300, "0x" + "a" * 40)
        with Session(self.engine) as s:
            job = s.get(Job, self.job_id)
            job.spec = dict(job.spec, model={"id": model})
            for pid in [self.b, self.c]:
                gpu = GpuHardware(model="GPU", compute_cap="8.6", vram_mib=6144)
                s.add(gpu)
                s.flush()
                provider = s.get(Provider, pid)
                provider.physical_gpu_id = gpu.id
                provider.capacity_mib = 6144 if pid == self.b else 1024
            s.commit()
        self.quality = self.orch.quality = QuorumQuality({SIGNER, "server"}, 1, final_timeout_seconds=0.01)

    def ask(self, callback):
        def make_task(*args):
            task = EvaluationTask(*args)
            task.done.wait = lambda seconds: callback(task)
            return task
        with patch("ekido_coordinator.quality_service.EvaluationTask", make_task):
            if self.state() == "RUNNING":
                return self.orch.on_run_finished(self.job_id, 1)
            return self.orch.evaluate_final(self.job_id)

    def claim(self, pid, free=4096):
        return self.quality.claim(SIGNER, provider_id=pid, device="cuda", free_mib=free)

    def test_only_free_second_device_can_claim_and_sign(self):
        self.prepare()

        def check(task):
            self.assertIsNone(self.quality.claim("server"))
            self.assertIsNone(self.claim(self.a))
            self.assertIsNone(self.claim(self.c))
            self.assertIsNone(self.claim(self.b, 4095))
            self.net.connected.remove(self.b)
            self.assertIsNone(self.claim(self.b))
            self.net.connected.add(self.b)
            with Session(self.engine) as s:
                self.assertTrue(self.orch.hold(s, self.b, "other"))
                self.assertIsNone(self.claim(self.b))
                self.orch.release("other")
                claim = self.claim(self.b)
                self.assertEqual(claim["task_id"], task.task_id)
                self.assertEqual(claim["verification_provider_id"], self.b)
                self.assertIn(self.b, self.orch.busy(s))
            report = dict(job_id=self.job_id, checkpoint_hash=task.checkpoint_hash, reference_checkpoint_hash=None,
                          is_final=True, signer=SIGNER, verdict="PASS")
            _, report["signature"] = sign_document(report, KEY)
            self.quality.submit(task.task_id, report)
            return True

        self.assertEqual(self.ask(check), "COMPLETED")
        self.assertFalse(self.orch._held)

    def test_timeout_retries_elsewhere_then_refunds_after_wait(self):
        self.prepare()
        finished = []
        self.orch.on_job_finished = finished.append
        claims = []
        for _ in range(3):
            self.assertEqual(self.ask(lambda task: claims.append(self.claim(self.b))), "VALIDATING")
        self.assertIsNotNone(claims[0])
        self.assertEqual(claims[1:], [None, None])
        self.assertFalse(self.orch._held)
        self.assertEqual(self.orch.end_stuck_checks(0), [])
        with Session(self.engine) as s:
            s.get(Job, self.job_id).deadline = datetime.now(timezone.utc) - timedelta(minutes=1)
            s.commit()
        self.assertEqual(self.orch.end_stuck_checks(1), [])
        self.assertEqual(self.orch.end_stuck_checks(0), [self.job_id])
        self.assertEqual(finished, [self.job_id])
        self.assertEqual(self.state(), "FAILED")
        self.assertEqual(self.events("job.state_changed")[-1]["data"]["reason"], NO_CHECK_DEVICE)

    def test_no_device_at_all_goes_to_refund_once(self):
        self.prepare()
        finished = []
        self.orch.on_job_finished = finished.append
        self.net.connected = {self.a}
        self.orch.on_run_finished(self.job_id, 1)
        with Session(self.engine) as s:
            s.get(Job, self.job_id).deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
            s.commit()
        self.orch.evaluate_final(self.job_id)
        self.assertEqual(self.orch.end_stuck_checks(0), [])
        self.orch.evaluate_final(self.job_id)
        self.assertEqual(self.orch.end_stuck_checks(0), [self.job_id])
        self.assertEqual(self.orch.end_stuck_checks(0), [])
        self.assertEqual(finished, [self.job_id])

    def test_cpu_needs_free_ram_and_respects_cap(self):
        self.prepare()
        with Session(self.engine) as s:
            s.get(Provider, self.b).capacity_mib = 8192
            s.commit()
        self.assertFalse(self.orch._reserve_verifier(self.job_id, self.b, "cpu", 8191, set()))
        self.assertTrue(self.orch._reserve_verifier(self.job_id, self.b, "cpu", 8192, set()))

    def test_small_model_still_allows_server(self):
        self.prepare("Qwen/Qwen2.5-0.5B-Instruct")
        claims = []
        self.ask(lambda task: claims.append(self.quality.claim("server")))
        self.assertEqual(claims[0]["job_id"], self.job_id)


del Fixture
