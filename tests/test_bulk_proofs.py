"""A bulk run's hashes come in over the operator API and go on the chain in the same batches as the jobs' proofs."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import unittest
import uuid
from datetime import datetime, timezone

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ekido_core import proofs as core_proofs
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.models import Job
from ekido_coordinator.proof_batcher import Batcher, record_proof, verify_on_chain

try:
    from test_proof_batcher import FakeAnchor
except ImportError:
    from tests.test_proof_batcher import FakeAnchor

LOCAL = {"base_url": "http://127.0.0.1:8000", "client": ("127.0.0.1", 50000)}
REMOTE = {"base_url": "http://192.168.1.20:8000", "client": ("192.168.1.50", 50000)}
RUN, PHONE = str(uuid.uuid4()), str(uuid.uuid4())
BODY = {"terms_hash": "a" * 64, "verdict_hash": "b" * 64, "milli_paise": {PHONE: 1250}}


class BulkProofTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(Settings(database_url="sqlite://", _env_file=None))
        self.client = TestClient(self.app, **LOCAL)
        self.session = Session(self.app.state.engine)
        self.addCleanup(self.session.close)

    def put(self, run=RUN, **change):
        return self.client.put(f"/bulk-proofs/{run}", json={**BODY, **change})

    def test_a_runs_proof_goes_on_the_chain_with_a_jobs_and_can_be_checked(self):
        self.assertEqual(self.put().json(), {"batch": {"status": "WAITING"}})
        record_proof(self.session, job_id="job-1", terms_hash="c" * 64, verdict_hash="d" * 64, payouts={"a": 5})
        chain = FakeAnchor()
        Batcher(self.app.state.engine, chain).run_once()

        reply = self.client.get(f"/bulk-proofs/{RUN}")
        proof = reply.json()
        self.assertEqual((proof["batch"]["status"], proof["batch"]["count"], len(chain.batches)), ("ANCHORED", 2, 1))
        self.assertEqual((proof["record"]["job_id"], proof["record"]["terms_hash"], proof["record"]["verdict_hash"]), (RUN, "a" * 64, "b" * 64))
        self.assertTrue(core_proofs.verify_proof({k: proof[k] for k in ("record", "index", "tree_size", "path")}, chain.batches[0][0].hex(), count=2))
        self.assertTrue(verify_on_chain(self.session, chain, RUN))
        self.assertNotIn(PHONE, reply.text)  # the customer never learns which phones did the work

    def test_sending_it_twice_changes_nothing_and_another_proof_is_refused(self):
        self.assertEqual([self.put().status_code for _ in range(2)], [200, 200])
        for change in ({"terms_hash": "e" * 64}, {"verdict_hash": "e" * 64}, {"milli_paise": {PHONE: 1}}):
            with self.subTest(change=change):
                self.assertEqual(self.put(**change).status_code, 409)

    def test_wrong_requests_are_refused(self):
        for change in ({"terms_hash": "A" * 64}, {"verdict_hash": ""}, {"milli_paise": {}}, {"milli_paise": {PHONE: 0}}, {"milli_paise": {PHONE: 1.5}},
                       {"milli_paise": {"someone": 1}}, {"rows": ["text"]}):
            with self.subTest(change=change):
                self.assertEqual(self.put(**change).status_code, 422)
        self.assertEqual(self.put(run="not-a-run").status_code, 422)

    def test_an_unknown_run_and_a_jobs_id_are_not_answered(self):
        self.assertEqual(self.client.get(f"/bulk-proofs/{RUN}").status_code, 404)
        job = Job(onchain_id="0x" + "1" * 64, spec={}, spec_hash="a" * 64, policy={}, policy_hash="b" * 64, budget=1, deadline=datetime.now(timezone.utc))
        self.session.add(job)
        self.session.commit()
        self.assertEqual(self.put(run=job.id).status_code, 409)
        self.assertEqual(self.client.get(f"/bulk-proofs/{job.id}").status_code, 404)

    def test_another_machine_needs_the_operator_token(self):
        stranger = TestClient(self.app, **REMOTE)
        self.assertEqual(stranger.put(f"/bulk-proofs/{RUN}", json=BODY).status_code, 401)
        self.assertEqual(stranger.get(f"/bulk-proofs/{RUN}").status_code, 401)


if __name__ == "__main__":
    unittest.main()
