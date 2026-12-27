"""A customer's download when the job's checkpoints are stored encrypted (GPCK/2): they get the weights, never the locked file."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from decimal import Decimal

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from ekido_core import jobkeys
from ekido_coordinator import job_keys, jobs
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.models import Checkpoint, Job, JobKey

WEIGHTS = b"the trained weights" * 50


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Download(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.app = create_app(Settings(database_url="sqlite://", artifact_dir=tmp.name, demo_mode=True, _env_file=None))
        self.client = TestClient(self.app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1:8000")
        with Session(self.app.state.engine) as s:
            job = jobs.create_job(s, spec={"template": "synthetic-linear/v1"}, policy={}, budget=Decimal("5"), deadline_seconds=600)
            self.job_id = job.id
            self.recipient = s.scalar(select(JobKey.recipient).where(JobKey.job_id == job.id))
            s.commit()

    def accept(self, stored: bytes, entry: dict, fmt: str):
        digest = sha(stored)
        path = self.app.state.store.path_for(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(stored)
        manifest = {"format": fmt, "files": {"trainable.safetensors": {"sha256": digest, "bytes": len(stored), **entry}}}
        with Session(self.app.state.engine) as s:
            s.add(Checkpoint(job_id=self.job_id, manifest_hash="a" * 64, logical_step=400, fencing_token=1, state="ACCEPTED", manifest=manifest, signer="0x0"))
            s.get(Job, self.job_id).state = "SETTLED"  # a customer downloads after the job has ended
            s.commit()
        return path

    def seal(self, data: bytes = WEIGHTS) -> bytes:
        return jobkeys.encrypt_bytes(data, self.recipient)

    def get(self):
        return self.client.get(f"/jobs/{self.job_id}/model")

    def test_an_encrypted_model_is_opened_for_the_customer(self):
        self.accept(self.seal(), {"plaintext_sha256": sha(WEIGHTS), "plaintext_bytes": len(WEIGHTS)}, "GPCK/2")
        response = self.get()
        self.assertEqual(response.status_code, 200, response.text[:300])
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        self.assertEqual(archive.read("trainable.safetensors"), WEIGHTS)
        self.assertEqual(json.loads(archive.read("manifest.json"))["files"]["trainable.safetensors"]["plaintext_sha256"], sha(archive.read("trainable.safetensors")))
        self.assertIn("plaintext_sha256", archive.read("README.txt").decode())

    def test_a_plain_model_downloads_as_before(self):
        self.accept(WEIGHTS, {}, "GPCK/1")
        archive = zipfile.ZipFile(io.BytesIO(self.get().content))
        self.assertEqual(archive.read("trainable.safetensors"), WEIGHTS)
        self.assertNotIn("plaintext_sha256", archive.read("README.txt").decode())

    def test_after_delete_my_data_the_model_is_gone_and_the_answer_says_so(self):
        self.accept(self.seal(), {"plaintext_sha256": sha(WEIGHTS)}, "GPCK/2")
        with Session(self.app.state.engine) as s:
            self.assertTrue(job_keys.destroy(s, self.job_id))
        response = self.get()
        self.assertEqual(response.status_code, 410)
        self.assertIn("deleted", response.json()["detail"])

    def test_weights_that_are_not_what_the_provider_signed_are_refused(self):
        self.accept(self.seal(b"other weights"), {"plaintext_sha256": sha(WEIGHTS)}, "GPCK/2")
        self.assertEqual(self.get().status_code, 500)

    def test_a_blob_locked_to_another_key_is_refused_without_details(self):
        self.accept(jobkeys.encrypt_bytes(WEIGHTS, jobkeys.create_job_key().recipient), {"plaintext_sha256": sha(WEIGHTS)}, "GPCK/2")
        response = self.get()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("AGE-SECRET-KEY", response.text)

    def test_a_stored_file_that_changed_is_refused(self):
        path = self.accept(self.seal(), {"plaintext_sha256": sha(WEIGHTS)}, "GPCK/2")
        path.write_bytes(b"changed")
        self.assertEqual(self.get().status_code, 500)


if __name__ == "__main__":
    unittest.main()
