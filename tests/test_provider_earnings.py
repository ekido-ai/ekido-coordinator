"""A device owner reads their own earnings by signing with the device's wallet, and can check a payout against the chain."""
import time
from decimal import Decimal

from eth_account import Account
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ekido_core import proofs as core_proofs
from ekido_core.signing import sign_document
from ekido_coordinator.main import EARNINGS_KIND
from ekido_coordinator.models import Provider, Wallet
from ekido_coordinator.proof_batcher import Batcher

try:
    from test_fiat_proofs import FakeAnchor, FiatProofs as Base
except ImportError:  # run as tests.<module>
    from tests.test_fiat_proofs import FakeAnchor, FiatProofs as Base

MINE, OTHER = "0x" + "1" * 64, "0x" + "2" * 64
REMOTE = {"base_url": "http://192.168.1.20:8000", "client": ("192.168.1.50", 50000)}


class ProviderEarningsTest(Base):
    def setUp(self):
        super().setUp()
        self.remote = TestClient(self.app, **REMOTE)
        with Session(self.engine) as s:
            wallet = Wallet(address=Account.from_key(OTHER).address.lower(), role="provider")
            s.add(wallet)
            s.flush()
            s.add(Provider(name="B", wallet_id=wallet.id, kind="REAL", price_per_step=Decimal("0.001"), enrolled_key="signer-b"))
            s.commit()

    def ask(self, key=MINE, signer=None, **changes):
        doc = {"kind": EARNINGS_KIND, "wallet": Account.from_key(key).address, "ts": int(time.time()), **changes}
        return self.remote.post("/providers/earnings", json={"document": doc, "signature": sign_document(doc, signer or key)[1]})

    def test_the_owner_sees_what_the_device_earned_and_where_its_proof_is(self):
        job = self.job()
        self.assertEqual(self.ask().json(), {"currency": "INR", "total_paise": 0, "complete": True, "jobs": []})
        self.service.on_job_finished(job)
        waiting = self.ask().json()
        self.assertEqual((waiting["total_paise"], waiting["jobs"][0]["job_id"], waiting["jobs"][0]["proof"]["status"]), (10_000, job, "WAITING"))
        Batcher(self.engine, FakeAnchor()).run_once()
        done = self.ask().json()["jobs"][0]["proof"]
        self.assertEqual(done["status"], "ANCHORED")
        self.assertTrue(done["tx_hash"])

    def test_one_payout_can_be_checked_with_our_own_library(self):
        job = self.job()
        self.service.on_job_finished(job)
        Batcher(self.engine, FakeAnchor()).run_once()
        got = self.ask(job_id=job).json()
        proof, evidence = got["proof"], got["evidence"]
        self.assertEqual(evidence["payouts"], {self.provider: 10_000})
        self.assertTrue(core_proofs.verify_payouts(proof["record"], evidence["payouts"], bytes.fromhex(evidence["salt"])))
        self.assertTrue(core_proofs.verify_proof({k: proof[k] for k in ("record", "index", "tree_size", "path")}, proof["batch"]["root"], count=proof["batch"]["count"]))

    def test_nobody_reads_another_wallets_earnings(self):
        job = self.job()
        self.service.on_job_finished(job)
        self.assertEqual(self.ask(signer=OTHER).status_code, 401)  # names my wallet, signs with theirs
        self.assertEqual(self.ask(key=OTHER).json()["jobs"], [])
        self.assertEqual(self.ask(key=OTHER, job_id=job).status_code, 404)
        self.assertEqual(self.ask(key="0x" + "9" * 64).json()["total_paise"], 0)  # a wallet we never saw

    def test_a_signature_made_for_joining_or_an_old_one_is_refused(self):
        for bad in ({"kind": "gpuchain.provider_join.v1"}, {"ts": int(time.time()) - 3600}, {"ts": True}, {"wallet": "0x1"}, {"job_id": 5}):
            with self.subTest(bad=bad):
                self.assertEqual(self.ask(**bad).status_code, 422)

    def test_our_platform_reads_one_wallet_with_the_operator_token_only(self):
        job = self.job()
        self.service.on_job_finished(job)
        path = f"/providers/{Account.from_key(MINE).address}/earnings"
        self.assertIn(self.remote.get(path).status_code, (401, 403))
        ours = TestClient(self.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
        seen = ours.get(path).json()
        self.assertEqual((seen["name"], seen["total_paise"], seen["jobs"][0]["job_id"]), ("A", 10_000, job))
        self.assertEqual(ours.get("/providers/0x" + "9" * 40 + "/earnings").status_code, 404)

    def test_the_public_money_preview_of_a_rupee_job_invents_no_sums(self):
        job = self.job()
        self.service.on_job_finished(job)
        shown = TestClient(self.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)).get(f"/jobs/{job}/settlement-preview").json()
        self.assertEqual((shown["payment_rail"], shown["payouts"], shown["refund"]), ("fiat", {}, None))

    def test_total_counts_all_paid_jobs_settled_at_and_single_job_lookup_ignores_limit(self):
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        from ekido_coordinator import proof_batcher
        from ekido_coordinator.models import JobTransition, Proof

        base_time = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        job_ids = []
        for idx in range(3):
            self.books.status = "HELD"
            jid = self.job()
            self.service.on_job_finished(jid)
            with Session(self.engine) as s:
                proof = s.query(Proof).filter(Proof.job_id == jid).one()
                proof.created_at = base_time + timedelta(minutes=idx)
                tr = s.query(JobTransition).filter(JobTransition.job_id == jid, JobTransition.to_state == "SETTLED").one()
                tr.created_at = base_time + timedelta(minutes=idx, seconds=30)
                s.commit()
            job_ids.append(jid)
        # Add a bulk proof whose key contains our provider id as a suffix: must not count.
        with Session(self.engine) as s:
            proof_batcher.record_proof(s, job_id="bulk-run-1", terms_hash="a" * 64, verdict_hash="b" * 64,
                                       payouts={f"device-milli-paise:{self.provider}": 777_777})
        wallet = Account.from_key(MINE).address
        with Session(self.engine) as s:
            cut = proof_batcher.earnings_of(s, wallet, limit=2)
            exact = proof_batcher.earnings_of(s, wallet, limit=3)
        self.assertEqual(cut["total_paise"], 30_000)
        self.assertFalse(cut["complete"])
        self.assertEqual([j["job_id"] for j in cut["jobs"]], [job_ids[2], job_ids[1]])
        self.assertEqual(cut["jobs"][0]["settled_at"], (base_time + timedelta(minutes=2, seconds=30)).isoformat())
        self.assertEqual(exact["total_paise"], 30_000)
        self.assertTrue(exact["complete"])
        self.assertEqual(len(exact["jobs"]), 3)
        # Single job route must NOT call earnings_of (must look up the single proof directly, even past the limit).
        Batcher(self.engine, FakeAnchor()).run_once()
        with patch.object(proof_batcher, "earnings_of", side_effect=AssertionError("must not scan the limited list")):
            got = self.ask(job_id=job_ids[0])
            denied = self.ask(key=OTHER, job_id=job_ids[0])
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json()["job_id"], job_ids[0])
        self.assertEqual(denied.status_code, 404)
        # Operator route returns settled_at too.
        ours = TestClient(self.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
        seen = ours.get(f"/providers/{wallet}/earnings").json()
        self.assertEqual(seen["total_paise"], 30_000)
        self.assertIn("settled_at", seen["jobs"][0])
