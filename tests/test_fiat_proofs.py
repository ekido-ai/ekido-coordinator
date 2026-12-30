"""A job paid in rupees gets a proof when it is paid out, and it goes on the chain like any other."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import unittest
from decimal import Decimal

from eth_account import Account
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from ekido_core.canonical import document_hash
from ekido_coordinator import jobs
from ekido_coordinator.fiat_settlement import FiatSettlement
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.models import Checkpoint, Job, Proof, Provider, QualityDecision, Wallet
from ekido_coordinator.proof_batcher import Batcher, payout_evidence, verify_on_chain

try:
    from test_proof_batcher import FakeAnchor
except ImportError:
    from tests.test_proof_batcher import FakeAnchor

LOCAL = {"base_url": "http://127.0.0.1:8000", "client": ("127.0.0.1", 50000)}
REMOTE = {"base_url": "http://192.168.1.20:8000", "client": ("192.168.1.50", 50000)}
TERMS = "a" * 64
REPORTS = [{"signer": "0x1", "verdict": "PASS", "metrics": {"accuracy": 0.7833333333333333}}, {"signer": "0x2", "verdict": "PASS"}]


def model_of(job_id):
    """The hash of the job's accepted checkpoint: unique for each job, as in the table."""
    return job_id.replace("-", "") * 2


class Books:
    """The Platform's side: it keeps the order and what it paid."""

    def __init__(self):
        self.status, self.paid, self.says_terms, self.down = "HELD", {}, True, False

    def order(self, job_id):
        if self.down:
            raise ConnectionError("Platform down")
        found = {"order_id": "o", "status": self.status, "provider_budget_paise": 10_000}
        return {**found, "terms_hash": TERMS, "payouts": self.paid} if self.says_terms else found

    def settle(self, job_id, payouts):
        self.status, self.paid = "SETTLED", payouts

    def refund(self, job_id):
        self.status = "REFUNDED"


class FiatProofs(unittest.TestCase):
    def setUp(self):
        self.app = create_app(Settings(database_url="sqlite://", _env_file=None))
        self.engine, self.books = self.app.state.engine, Books()
        self.service = FiatSettlement(self.engine, self.books)
        with Session(self.engine) as s:
            wallet = Wallet(address=Account.from_key("0x" + "1" * 64).address.lower(), role="provider")
            s.add(wallet)
            s.flush()
            provider = Provider(name="A", wallet_id=wallet.id, kind="REAL", price_per_step=Decimal("0.001"), enrolled_key="signer-a")
            s.add(provider)
            s.commit()
            self.provider = provider.id

    def job(self, state="COMPLETED", decided=True, rail="fiat"):
        with Session(self.engine) as s:
            job = jobs.create_job(s, spec={"n": 1}, policy={}, budget=Decimal("5"), deadline_seconds=600)
            job.state, job.payment_rail = state, rail
            s.add(Checkpoint(job_id=job.id, manifest_hash=model_of(job.id), logical_step=10, fencing_token=1, state="ACCEPTED", manifest={}, signer="signer-a"))
            if decided:
                s.add(QualityDecision(job_id=job.id, checkpoint_hash=model_of(job.id), reports=REPORTS))
            s.commit()
            return job.id

    def proof(self, job_id):
        with Session(self.engine) as s:
            return s.scalar(select(Proof).where(Proof.job_id == job_id))

    def test_a_paid_out_job_gets_its_proof_and_the_chain_confirms_it(self):
        job_id = self.job()
        self.assertEqual(self.service.on_job_finished(job_id), "settled")
        proof = self.proof(job_id)
        self.assertEqual((proof.terms_hash, proof.payouts), (TERMS, {self.provider: 10_000}))
        self.assertEqual(proof.verdict_hash, document_hash({"job_id": job_id, "checkpoint_hash": model_of(job_id), "reports": REPORTS}))
        client = TestClient(self.app, **LOCAL)
        self.assertEqual(client.get(f"/jobs/{job_id}/proof").json(), {"batch": {"status": "WAITING"}})
        chain = FakeAnchor()
        Batcher(self.engine, chain).run_once()
        shown = client.get(f"/jobs/{job_id}/proof")
        self.assertEqual(shown.json()["batch"]["status"], "ANCHORED")
        self.assertNotIn(self.provider, shown.text)  # the customer never learns who trained it
        with Session(self.engine) as s:
            self.assertTrue(verify_on_chain(s, chain, job_id))
            self.assertIsNotNone(payout_evidence(s, job_id, self.provider))

    def test_a_failed_first_try_never_holds_up_the_payment_and_the_sweep_records_it(self):
        job_id = self.job()
        settle = self.books.settle

        def settle_then_fall(*args):
            settle(*args)
            self.books.down = True

        self.books.settle = settle_then_fall
        with self.assertLogs("ekido_coordinator.fiat_settlement", level="ERROR"):
            self.assertEqual(self.service.on_job_finished(job_id), "settled")
        self.assertIsNone(self.proof(job_id))
        self.books.down = False
        self.service.sweep()
        self.assertEqual(self.proof(job_id).payouts, {self.provider: 10_000})
        self.service.sweep()  # nothing left to do, and the same proof stays

    def test_a_settlement_finished_later_proves_what_was_really_paid(self):
        job_id = self.job()
        self.books.settle(job_id, {"someone": 9_999, "else": 1})  # paid by an attempt whose reply was lost, at the rates of that moment
        self.assertEqual(self.service.on_job_finished(job_id), "settled")
        self.assertEqual(self.proof(job_id).payouts, {"someone": 9_999, "else": 1})

    def test_a_job_from_before_proofs_gets_one_from_the_sweep(self):
        job_id = self.job(state="SETTLED")
        self.books.settle(job_id, {self.provider: 10_000})
        self.service.sweep()
        self.assertIsNotNone(self.proof(job_id))

    def test_no_proof_without_a_payout_a_signed_verdict_or_the_terms(self):
        failed = self.job(state="FAILED")
        self.assertEqual(self.service.on_job_finished(failed), "refunded")
        self.assertIsNone(self.proof(failed))
        unchecked = self.job(decided=False)
        self.books.status = "HELD"
        self.assertEqual(self.service.on_job_finished(unchecked), "settled")
        self.assertIsNone(self.proof(unchecked))
        self.books.says_terms = False  # a Platform from before this change: wait for the new one, don't guess
        older = self.job(state="SETTLED")
        self.assertEqual(self.service.record_missing_proofs(), 0)
        self.assertIsNone(self.proof(older))
        self.books.says_terms = True
        self.assertEqual(self.service.record_missing_proofs(), 1)

    def test_a_chain_job_is_left_to_the_chain_rail(self):
        job_id = self.job(state="SETTLED", rail=None)
        self.books.settle(job_id, {self.provider: 10_000})
        self.service.sweep()
        self.assertIsNone(self.proof(job_id))

    def test_the_public_cannot_read_a_jobs_proof(self):
        job_id = self.job()
        self.service.on_job_finished(job_id)
        self.assertEqual(TestClient(self.app, **REMOTE).get(f"/jobs/{job_id}/proof").status_code, 401)
        self.assertEqual(TestClient(self.app, **LOCAL).get("/jobs/none/proof").status_code, 404)


if __name__ == "__main__":
    unittest.main()
