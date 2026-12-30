"""Every paid job's proof, batched into a Merkle tree and anchored on Base Sepolia (ticket C25).

1. `record_proof` stores a job's proof: its terms hash, its verdict hash, its payout split and a random salt for that split.
   Recording the same proof again changes nothing; recording a different one for the same job is refused. The proof record holds
   only `sha256(salt || split)`, so a customer who holds their record cannot hash guessed splits to find out which providers trained
   their job (core #99); the salt and split go only to the operator and the paid providers (`payout_evidence`).
2. `Batcher.run_once` takes the proofs not yet in a batch, builds the tree (`ekido_core.proofs`), fixes the batch
   (a PENDING row, with each proof's place in it) and writes the root to the ProofAnchor contract.
3. Crash safety: the batch is fixed *before* the write, so a retry rebuilds nothing and anchors the same root. Before
   sending, the contract is asked whether the root is already there, so a write that succeeded but was never recorded here
   is finished, not repeated.
4. After the write, the root and count are read back from the contract and must match; a difference marks the batch MISMATCH
   and stops, instead of pretending it worked.
5. `proof_for_job` gives a customer their record, place and audit path; `verify_on_chain` checks it against the contract.

The contract holds no money and only this coordinator's address may write to it. It is deployed only after Piyush's "haan".
Settlement records the proof of a passed job: `SettlementService` for one paid on-chain, `FiatSettlement` for one paid in rupees.
A finished bulk run on phones gets one through `PUT /bulk-proofs/{run_id}`; its `job_id` is the run's ID.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Protocol

from eth_account import Account
from sqlalchemy import BigInteger, cast, func, literal, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from web3 import Web3

from ekido_core import proofs as core_proofs
from .chain import sender_lock
from .models import JobTransition, Proof, ProofBatch, Provider, Wallet

log = logging.getLogger(__name__)

ANCHORED, PENDING, MISMATCH = "ANCHORED", "PENDING", "MISMATCH"
MAX_BATCH = 1000


def _function(name: str, inputs: dict[str, str], outputs: dict[str, str], mutability: str) -> dict:
    def typed(fields: dict[str, str]) -> list[dict]:
        return [{"name": field, "type": kind, "internalType": kind} for field, kind in fields.items()]

    return {"type": "function", "name": name, "inputs": typed(inputs), "outputs": typed(outputs), "stateMutability": mutability}


# The functions of ekido-contracts/src/ProofAnchor.sol that we call. Kept here so that a server needs no compiled contract file; the tests
# compare them with the compiled contract, and write to a real one.
ANCHOR_ABI = [
    _function("anchor", {"root": "bytes32", "count": "uint64"}, {"id": "uint256"}, "nonpayable"),
    _function("getBatch", {"id": "uint256"}, {"root": "bytes32", "count": "uint64", "time": "uint64"}, "view"),
    _function("isAnchored", {"root": "bytes32"}, {"found": "bool", "id": "uint256"}, "view"),
    _function("batchCount", {}, {"": "uint256"}, "view"),
]


class ProofError(RuntimeError):
    pass


class AnchorClient(Protocol):
    """The ProofAnchor contract as we use it. Tests pass a fake; production passes `Web3AnchorClient`."""

    def is_anchored(self, root: bytes) -> tuple[bool, int]:
        """Whether the root is in the contract, and its batch id."""

    def get_batch(self, batch_id: int) -> tuple[bytes, int, int]:
        """(root, count, time) of an anchored batch."""

    def anchor(self, root: bytes, count: int) -> str:
        """Write a batch; returns the transaction hash. Reverts if the root is already there."""


class Web3AnchorClient:
    def __init__(self, rpc_url: str, anchor_address: str, private_key: str, *, timeout: float = 120.0):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 30}))
        self.contract = self.w3.eth.contract(address=Web3.to_checksum_address(anchor_address), abi=ANCHOR_ABI)
        self.account = Account.from_key(private_key)
        self.timeout = timeout
        self._lock = sender_lock(self.account.address)  # shared with the escrow client: settlements use the same wallet

    def is_anchored(self, root: bytes) -> tuple[bool, int]:
        found, batch_id = self.contract.functions.isAnchored(root).call()
        return bool(found), int(batch_id)

    def get_batch(self, batch_id: int) -> tuple[bytes, int, int]:
        root, count, time = self.contract.functions.getBatch(batch_id).call()
        return bytes(root), int(count), int(time)

    def anchor(self, root: bytes, count: int) -> str:
        call = self.contract.functions.anchor(root, count)
        with self._lock:
            sender = {"from": self.account.address}
            gas = int(call.estimate_gas(sender, "pending") * 1.3)
            tx = call.build_transaction({**sender, "gas": gas, "nonce": self.w3.eth.get_transaction_count(self.account.address, "pending"), "chainId": self.w3.eth.chain_id})
            tx_hash = self.w3.eth.send_raw_transaction(self.account.sign_transaction(tx).raw_transaction)
            receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=self.timeout)
        if receipt["status"] != 1:
            raise ProofError(f"anchor reverted in {tx_hash.hex()}")
        return "0x" + tx_hash.hex().removeprefix("0x")


# ---------------------------------------------------------------------------------------------------- recording


def record_proof(session: Session, *, job_id: str, terms_hash: str, verdict_hash: str, payouts: dict[str, int], salt: bytes | None = None) -> Proof:
    """Store a paid job's proof. Idempotent; a different proof for the same job is refused.

    The proof gets a fresh random salt (`ekido_core.proofs.new_salt()`) unless one is given (tests do), so a caller cannot forget it. The salt
    is what keeps the providers hidden from the customer: it is stored here and given only to the operator and the paid providers
    (`payout_evidence`), never in the customer's proof (`proof_for_job`)."""
    existing = session.scalar(select(Proof).where(Proof.job_id == job_id))
    if existing is not None:
        if existing.payouts_salt is None:
            raise ProofError(f"the proof for job {job_id} was recorded before payout salting and cannot be used")
        core_proofs.proof_record(job_id, terms_hash, verdict_hash, payouts, bytes.fromhex(existing.payouts_salt))  # validates the inputs again
        same_salt = salt is None or salt.hex() == existing.payouts_salt
        if not same_salt or (existing.terms_hash, existing.verdict_hash, existing.payouts) != (terms_hash, verdict_hash, dict(payouts)):
            raise ProofError(f"job {job_id} already has a different proof")
        return existing
    chosen = core_proofs.new_salt() if salt is None else salt
    core_proofs.proof_record(job_id, terms_hash, verdict_hash, payouts, chosen)  # validates everything before anything is stored
    proof = Proof(job_id=job_id, terms_hash=terms_hash, verdict_hash=verdict_hash, payouts=dict(payouts), payouts_salt=bytes(chosen).hex())
    session.add(proof)
    session.commit()
    return proof


def _record(proof: Proof) -> dict:
    if proof.payouts_salt is None:
        raise ProofError(f"the proof for job {proof.job_id} has no payout salt (recorded before salting); it cannot go in a batch")
    return core_proofs.proof_record(proof.job_id, proof.terms_hash, proof.verdict_hash, proof.payouts, bytes.fromhex(proof.payouts_salt))


def _members(session: Session, batch: ProofBatch) -> list[Proof]:
    return list(session.scalars(select(Proof).where(Proof.batch_id == batch.id).order_by(Proof.leaf_index)))


# ---------------------------------------------------------------------------------------------------- batching


class Batcher:
    def __init__(self, engine: Engine, client: AnchorClient, max_batch: int = MAX_BATCH):
        if max_batch < 1:
            raise ValueError("max_batch must be at least 1")
        self.engine, self.client, self.max_batch = engine, client, max_batch

    def run_once(self) -> ProofBatch | None:
        """Finish a pending batch if there is one, else batch and anchor what is waiting. None means nothing to do."""
        with Session(self.engine) as session:
            batch = session.scalar(select(ProofBatch).where(ProofBatch.status == PENDING).order_by(ProofBatch.created_at).limit(1))
            if batch is None:
                batch = self._form_batch(session)
            if batch is None:
                return None
            return self._anchor(session, batch)

    def _form_batch(self, session: Session) -> ProofBatch | None:
        waiting = list(session.scalars(select(Proof).where(Proof.batch_id.is_(None)).order_by(Proof.created_at, Proof.job_id).limit(self.max_batch)))
        if not waiting:
            return None
        root = core_proofs.batch_root([_record(p) for p in waiting])
        batch = ProofBatch(root=root.hex(), count=len(waiting), status=PENDING)
        session.add(batch)
        session.flush()
        for index, proof in enumerate(waiting):
            proof.batch_id, proof.leaf_index = batch.id, index
        session.commit()  # fixed before anything is sent: a retry anchors this same root
        return batch

    def _anchor(self, session: Session, batch: ProofBatch) -> ProofBatch:
        members = _members(session, batch)
        root = core_proofs.batch_root([_record(p) for p in members])
        if root.hex() != batch.root or len(members) != batch.count:
            batch.status = MISMATCH
            session.commit()
            raise ProofError(f"batch {batch.id} no longer matches its stored root; it was not anchored")
        found, onchain_id = self.client.is_anchored(root)
        if not found:
            batch.tx_hash = self.client.anchor(root, batch.count)
            found, onchain_id = self.client.is_anchored(root)
        if not found:
            raise ProofError(f"batch {batch.id}: the contract does not show the root after the write")
        stored_root, stored_count, _ = self.client.get_batch(onchain_id)  # read it back, don't assume
        if stored_root != root or stored_count != batch.count:
            batch.status = MISMATCH
            session.commit()
            raise ProofError(f"batch {batch.id}: the contract holds a different root or count than was sent")
        batch.status, batch.onchain_id = ANCHORED, onchain_id
        session.commit()
        log.info("anchored batch %s: %s proofs", batch.id, batch.count)
        return batch


# ---------------------------------------------------------------------------------------------------- checking


def proof_for_job(session: Session, job_id: str) -> dict | None:
    """The customer's proof: record, place, batch size and audit path, plus where the batch is. None if not batched yet."""
    proof = session.scalar(select(Proof).where(Proof.job_id == job_id))
    if proof is None or proof.batch_id is None:
        return None
    batch = session.get(ProofBatch, proof.batch_id)
    records = [_record(p) for p in _members(session, batch)]
    out = core_proofs.prove(records, proof.leaf_index)
    out["batch"] = {"root": "0x" + batch.root, "count": batch.count, "status": batch.status, "tx_hash": batch.tx_hash, "onchain_id": batch.onchain_id}
    return out


def payout_evidence(session: Session, job_id: str, payee: str | None = None) -> dict | None:
    """The split and its salt for one job: what a paid provider (or the operator) needs to check that the record commits to their pay,
    with `ekido_core.proofs.verify_payouts`. `payee` is the id of the provider asking, whose identity the caller has already
    authenticated; None means the operator. Anyone else, and an unknown job, gets None. The customer never calls this."""
    proof = session.scalar(select(Proof).where(Proof.job_id == job_id))
    if proof is None or proof.payouts_salt is None:
        return None
    if payee is not None and payee not in proof.payouts:
        return None
    return {"job_id": job_id, "payouts": dict(proof.payouts), "salt": proof.payouts_salt, "payouts_hash": _record(proof)["payouts_hash"]}


def _provider_ids_of(session: Session, wallet: str) -> set[str]:
    return set(session.scalars(select(Provider.id).join(Wallet, Wallet.id == Provider.wallet_id).where(Wallet.address == wallet.lower())))


def wallet_payout_evidence(session: Session, job_id: str, wallet: str) -> dict | None:
    """The split and salt for one job, looked up by job_id alone, only if this wallet earned a positive payout on it."""
    mine = _provider_ids_of(session, wallet)
    if not mine:
        return None
    proof = session.scalar(select(Proof).where(Proof.job_id == job_id))
    if proof is None or proof.payouts_salt is None:
        return None
    if sum(amount for payee, amount in proof.payouts.items() if payee in mine) <= 0:
        return None
    return payout_evidence(session, job_id)


def earnings_of(session: Session, wallet: str, limit: int = 1000) -> dict:
    """What a device's wallet earned from rupee jobs, newest first, and where each payout's proof is. The caller has already checked
    that the wallet itself is asking. A split names providers by id, so the wallet's own ids are looked up first."""
    mine = _provider_ids_of(session, wallet)
    if not mine:
        return {"currency": "INR", "total_paise": 0, "complete": True, "jobs": []}
    row_sum = sum((func.coalesce(cast(Proof.payouts[p].as_string(), BigInteger), 0) for p in sorted(mine)), literal(0))
    total_paise = int(session.scalar(select(func.coalesce(func.sum(row_sum), 0)).where(row_sum > 0)) or 0)
    shown = max(0, limit)
    rows = session.scalars(select(Proof).where(row_sum > 0).order_by(Proof.created_at.desc(), Proof.job_id).limit(shown + 1)).all()
    complete = len(rows) <= shown
    rows = rows[:shown]
    batches = {b.id: b for b in session.scalars(select(ProofBatch).where(ProofBatch.id.in_({r.batch_id for r in rows if r.batch_id})))}
    settled_times: dict[str, datetime] = {}
    if rows:
        for job_id, when in session.execute(
            select(JobTransition.job_id, JobTransition.created_at)
            .where(JobTransition.job_id.in_([r.job_id for r in rows]), JobTransition.to_state == "SETTLED")
            .order_by(JobTransition.seq)
        ):
            settled_times[job_id] = when
    jobs = []
    for row in rows:
        paise = sum(amount for payee, amount in row.payouts.items() if payee in mine)
        if not paise:
            continue
        batch = batches.get(row.batch_id)
        at = row.created_at.replace(tzinfo=row.created_at.tzinfo or timezone.utc).isoformat()
        settled = settled_times.get(row.job_id) or row.created_at
        settled_at = settled.replace(tzinfo=settled.tzinfo or timezone.utc).isoformat()
        jobs.append({"job_id": row.job_id, "earned_paise": paise, "at": at, "settled_at": settled_at,
                     "proof": {"status": batch.status if batch else "WAITING", "tx_hash": batch.tx_hash if batch else None}})
    return {"currency": "INR", "total_paise": total_paise, "complete": complete, "jobs": jobs}


def verify_on_chain(session: Session, client: AnchorClient, job_id: str) -> bool:
    """Rebuild the job's proof from our records and check it against what the contract actually holds."""
    found = proof_for_job(session, job_id)
    if found is None or found["batch"]["onchain_id"] is None or found["batch"]["status"] != ANCHORED:
        return False
    try:
        root, count, _ = client.get_batch(found["batch"]["onchain_id"])
    except Exception:  # the chain can't be reached, or the id is unknown: not verified
        return False
    return core_proofs.verify_proof({k: found[k] for k in ("record", "index", "tree_size", "path")}, "0x" + root.hex(), count=count)
