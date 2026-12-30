"""A job paid in rupees is settled or refunded through the Platform when it ends."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import io
import unittest
import urllib.error
from unittest.mock import patch
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from eth_account import Account
from sqlalchemy.orm import Session

from ekido_coordinator import job_keys, jobs
from ekido_coordinator.fiat_settlement import FiatSettlement, HttpPlatformPayments, NoOrder, split_paise
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.models import Checkpoint, Job, Provider, Wallet


class FakePlatform:
    def __init__(self, budget=10_000, known=True):
        self.budget, self.known = budget, known
        self.settled, self.refunded = [], []

    def order(self, job_id):
        if not self.known:
            raise NoOrder(job_id)
        return {"order_id": "o", "status": "HELD", "provider_budget_paise": self.budget}

    def settle(self, job_id, payouts):
        self.settled.append((job_id, payouts))

    def refund(self, job_id):
        if not self.known:
            raise NoOrder(job_id)
        self.refunded.append(job_id)


class Split(unittest.TestCase):
    def test_always_adds_up_exactly_and_follows_the_earnings(self):
        for budget in (1, 7, 100, 10_001, 999_999):
            for earned in ({"a": Decimal(1), "b": Decimal(1), "c": Decimal(1)}, {"a": Decimal("0.3"), "b": Decimal("0.7")}, {"a": Decimal(5)}):
                with self.subTest(budget=budget, earned=earned):
                    out = split_paise(budget, earned)
                    self.assertEqual(sum(out.values()), budget)
                    self.assertTrue(all(isinstance(v, int) and v > 0 for v in out.values()))
        self.assertEqual(split_paise(100, {"a": Decimal(3), "b": Decimal(1)}), {"a": 75, "b": 25})

    def test_nothing_earned_or_no_budget_gives_no_split(self):
        self.assertEqual(split_paise(100, {}), {})
        self.assertEqual(split_paise(100, {"a": Decimal(0)}), {})
        self.assertEqual(split_paise(0, {"a": Decimal(1)}), {})


class Settle(unittest.TestCase):
    def setUp(self):
        self.app = create_app(Settings(database_url="sqlite://", _env_file=None))
        self.engine = self.app.state.engine
        self.platform = FakePlatform()
        self.service = FiatSettlement(self.engine, self.platform)
        self.keys = {}
        with Session(self.engine) as s:
            for name, rate in (("A", "0.001"), ("B", "0.003")):
                key = "0x" + ("1" if name == "A" else "2") * 64
                wallet = Wallet(address=Account.from_key(key).address.lower(), role="provider")
                s.add(wallet)
                s.flush()
                provider = Provider(name=name, wallet_id=wallet.id, kind="REAL", price_per_step=Decimal(rate), enrolled_key="signer-" + name.lower())
                s.add(provider)
                s.flush()
                self.keys[name] = provider.id
            s.commit()

    def job(self, state, accepted=((10, "a"), (40, "b"))):
        with Session(self.engine) as s:
            job = jobs.create_job(s, spec={"n": state + str(len(accepted))}, policy={}, budget=Decimal("5"), deadline_seconds=600)
            job.state = state
            parent = None
            for i, (step, who) in enumerate(accepted):
                digest = f"{job.id[:8]}{i}".ljust(64, "f")
                s.add(Checkpoint(job_id=job.id, manifest_hash=digest, parent_hash=parent, logical_step=step, fencing_token=1, state="ACCEPTED", manifest={}, signer=f"signer-{who}"))
                parent = digest
            s.commit()
            return job.id

    def state_of(self, job_id):
        with Session(self.engine) as s:
            return s.get(Job, job_id).state

    def test_lost_settle_reply_recovers_even_if_the_split_has_changed(self):
        job_id = self.job("COMPLETED")

        class LostReply(FakePlatform):
            def order(self, job_id):
                return dict(super().order(job_id), status="SETTLED" if self.settled else "HELD")

            def settle(self, job_id, payouts):
                if self.settled:
                    if self.settled[0] != (job_id, payouts):
                        raise RuntimeError("ALREADY_SETTLED with a different split")
                    return
                super().settle(job_id, payouts)
                raise TimeoutError("reply lost")

        platform = LostReply()
        with self.assertRaises(TimeoutError):
            FiatSettlement(self.engine, platform).on_job_finished(job_id)
        self.assertEqual(self.state_of(job_id), "COMPLETED")
        with Session(self.engine) as s:
            s.get(Provider, self.keys["A"]).price_per_step = Decimal("0.002")
            s.commit()
        counts = FiatSettlement(self.engine, platform).sweep()
        self.assertEqual((self.state_of(job_id), counts["error"], len(platform.settled)), ("SETTLED", 0, 1))

    def test_crash_after_refund_confirmation_does_not_reverse_the_outcome(self):
        job_id = self.job("COMPLETED", accepted=((5, "a"),))
        with Session(self.engine) as s:
            s.get(Provider, self.keys["A"]).price_per_step = Decimal(0)
            s.commit()
        with patch.object(self.service, "_close", side_effect=SystemExit), self.assertRaises(SystemExit):
            self.service.on_job_finished(job_id)
        self.assertEqual(self.state_of(job_id), "COMPLETED")
        self.platform.order = lambda _: {"status": "REFUNDED", "provider_budget_paise": 10000}
        with Session(self.engine) as s:
            s.get(Provider, self.keys["A"]).price_per_step = Decimal("0.001")
            s.commit()
        FiatSettlement(self.engine, self.platform).sweep()
        self.assertEqual((self.state_of(job_id), self.platform.refunded), ("REFUNDED", [job_id]))
        self.assertEqual(self.platform.settled, [])

    def test_concurrent_close_accepts_only_the_same_winning_transition(self):
        job_id = self.job("COMPLETED")
        transition = jobs.transition

        def concurrent_transition(*args, **kwargs):
            with patch.object(jobs, "transition", transition):
                FiatSettlement(self.engine, self.platform)._close(job_id, "settled")
            transition(*args, **kwargs)

        with patch.object(jobs, "transition", concurrent_transition):
            self.assertEqual(self.service.sweep()["error"], 0)
        self.assertEqual(self.state_of(job_id), "SETTLED")

    def test_direct_close_between_sweep_scan_and_dispatch_is_not_an_error(self):
        job_id = self.job("COMPLETED")
        dispatch = self.service.on_job_finished

        def after_scan(key):
            FiatSettlement(self.engine, self.platform).on_job_finished(key)
            return dispatch(key)

        with patch.object(self.service, "on_job_finished", after_scan):
            counts = self.service.sweep()
        self.assertEqual((self.state_of(job_id), len(self.platform.settled)), ("SETTLED", 1))
        self.assertEqual(counts, {"settled": 0, "refunded": 0, "not-fiat": 0, "error": 0})

    def test_a_paid_or_refunded_job_reaches_an_ended_state_once(self):
        passed, failed, cancelled = self.job("COMPLETED"), self.job("FAILED", accepted=((5, "a"),)), self.job("CANCELLED", accepted=((5, "b"),))
        for job_id in (passed, failed, cancelled):
            self.service.on_job_finished(job_id)
        self.assertEqual([self.state_of(j) for j in (passed, failed, cancelled)], ["SETTLED", "REFUNDED", "CANCELLED"])
        self.assertTrue({self.state_of(passed), self.state_of(failed)} <= job_keys.ENDED_JOB_STATES)  # so "delete my data" can go ahead
        self.assertEqual(self.service.on_job_finished(passed), "done")
        self.assertEqual(len(self.platform.settled), 1)

    def test_a_passed_job_that_earned_nothing_ends_as_refunded(self):
        job_id = self.job("COMPLETED", accepted=((5, "a"),))
        with Session(self.engine) as s:
            s.get(Provider, self.keys["A"]).price_per_step = Decimal(0)
            s.commit()
        self.service.on_job_finished(job_id)
        self.assertEqual(self.state_of(job_id), "REFUNDED")

    def test_a_job_the_platform_has_not_confirmed_is_not_moved(self):
        class Refuses(FakePlatform):
            def settle(self, job_id, payouts):
                raise RuntimeError("the Platform answered 503")

        self.service.platform = Refuses()
        job_id = self.job("COMPLETED")
        with self.assertRaises(RuntimeError):
            self.service.on_job_finished(job_id)
        self.assertEqual(self.state_of(job_id), "COMPLETED")
        self.service.platform = FakePlatform(known=False)  # a chain job: no rupee order, so its state belongs to the chain rail
        for state in ("COMPLETED", "FAILED"):
            other = self.job(state, accepted=((5, "b"),))
            self.assertEqual(self.service.on_job_finished(other), "not-fiat")
            self.assertEqual(self.state_of(other), state)

    def expire(self, job_id):
        with Session(self.engine) as s:
            s.get(Job, job_id).deadline = datetime.now(timezone.utc) - timedelta(minutes=1)
            s.commit()

    def test_a_paid_job_that_never_started_is_refunded_after_its_deadline_and_only_then(self):
        late, waiting = self.job("OPEN", accepted=()), self.job("OPEN", accepted=((5, "a"),))
        self.assertEqual(self.service.sweep()["refunded"], 0)  # both still inside their deadline
        self.expire(late)
        self.assertEqual(self.service.sweep()["refunded"], 1)
        self.assertEqual((self.platform.refunded, self.state_of(late), self.state_of(waiting)), ([late], "CANCELLED", "OPEN"))

    def test_an_expired_job_is_left_alone_without_a_held_order(self):
        job_id = self.job("OPEN", accepted=())
        self.expire(job_id)
        for platform in (FakePlatform(known=False),):  # a chain job
            self.service.platform = platform
            self.assertEqual(self.service.cancel_expired(), [])

        class Refunded(FakePlatform):
            def order(self, job_id):
                return {"status": "REFUNDED"}

        class Down(FakePlatform):
            def order(self, job_id):
                raise RuntimeError("the Platform answered 503")

        self.service.platform = Refunded()
        self.assertEqual(self.service.cancel_expired(), [])
        self.service.platform = Down()
        with self.assertLogs("ekido_coordinator.fiat_settlement", level="ERROR"):
            self.assertEqual(self.service.cancel_expired(), [])
        self.assertEqual(self.state_of(job_id), "OPEN")

    def test_a_completed_job_pays_each_provider_by_what_it_earned_and_exactly_the_budget(self):
        job_id = self.job("COMPLETED")  # A: 10 steps x 0.001 = 0.01; B: 30 steps x 0.003 = 0.09
        self.assertEqual(self.service.on_job_finished(job_id), "settled")
        (called, payouts), = self.platform.settled
        self.assertEqual(called, job_id)
        self.assertEqual(payouts, {self.keys["A"]: 1000, self.keys["B"]: 9000})
        self.assertEqual(self.platform.refunded, [])

    def test_the_whole_provider_budget_is_shared_even_when_the_work_cost_less(self):
        # The product rule written in the module docstring: steps x rate only sets each share, never the total.
        job_id = self.job("COMPLETED", accepted=((1, "a"),))  # one step at 0.001: far less than the 10,000 paise budget
        self.assertEqual(self.service.on_job_finished(job_id), "settled")
        (_, payouts), = self.platform.settled
        self.assertEqual(payouts, {self.keys["A"]: 10_000})
        self.assertEqual(sum(payouts.values()), self.platform.budget)

    def test_a_failed_or_cancelled_job_refunds_the_customer(self):
        for state in ("FAILED", "CANCELLED"):
            job_id = self.job(state, accepted=((5, "a"),))
            self.assertEqual(self.service.on_job_finished(job_id), "refunded")
            self.assertIn(job_id, self.platform.refunded)
        self.assertEqual(self.platform.settled, [])

    def test_a_passed_job_that_earned_nothing_is_refunded_not_settled_empty(self):
        job_id = self.job("COMPLETED", accepted=((5, "a"),))
        with Session(self.engine) as s:
            s.get(Provider, self.keys["A"]).price_per_step = Decimal(0)
            s.commit()
        self.assertEqual(self.service.on_job_finished(job_id), "refunded")
        self.assertEqual(self.platform.settled, [])

    def test_a_job_with_no_paid_order_is_ignored_and_a_running_job_is_refused(self):
        self.platform.known = False
        self.assertEqual(self.service.on_job_finished(self.job("COMPLETED")), "not-fiat")
        self.assertEqual(self.service.on_job_finished(self.job("FAILED", accepted=((5, "a"),))), "not-fiat")
        with self.assertRaises(ValueError):
            self.service.on_job_finished(self.job("RUNNING"))
        with self.assertRaises(ValueError):
            self.service.on_job_finished("missing")

    def test_a_platform_that_cannot_be_reached_raises_and_the_sweep_counts_it(self):
        class Down(FakePlatform):
            def order(self, job_id):
                raise RuntimeError("the Platform answered 503")

        self.service.platform = Down()
        job_id = self.job("COMPLETED")
        with self.assertRaises(RuntimeError):
            self.service.on_job_finished(job_id)
        with self.assertLogs("ekido_coordinator.fiat_settlement", level="ERROR"):
            self.assertEqual(self.service.sweep()["error"], 1)

    def test_the_sweep_finishes_what_was_missed_and_repeating_it_calls_the_platform_again_safely(self):
        self.job("COMPLETED")
        self.job("FAILED", accepted=((5, "a"),))
        self.job("RUNNING")
        self.assertEqual(self.service.sweep(), {"settled": 1, "refunded": 1, "not-fiat": 0, "error": 0})

    def test_an_unknown_signer_is_an_error_not_a_guess(self):
        job_id = self.job("COMPLETED", accepted=((5, "z"),))
        with self.assertRaises(RuntimeError):
            self.service.on_job_finished(job_id)


class Wiring(unittest.TestCase):
    def test_off_by_default_and_on_only_with_both_settings(self):
        self.assertIsNone(create_app(Settings(database_url="sqlite://", _env_file=None)).state.fiat_settlement)
        for extra in ({"platform_url": "http://127.0.0.1:8010"}, {"platform_internal_token": "t"}):
            app = create_app(Settings(database_url="sqlite://", _env_file=None, **extra))
            self.assertIsNone(app.state.fiat_settlement)
        app = create_app(Settings(database_url="sqlite://", _env_file=None, platform_url="http://127.0.0.1:8010", platform_internal_token="t"))
        self.assertIsInstance(app.state.fiat_settlement, FiatSettlement)

    def test_the_orchestrator_calls_it_when_a_job_ends(self):
        app = create_app(Settings(database_url="sqlite://", _env_file=None, platform_url="http://127.0.0.1:8010", platform_internal_token="t"))
        calls = []
        app.state.fiat_settlement.on_job_finished = calls.append
        app.state.gateway.orchestrator._notify_finished("job-1")
        self.assertEqual(calls, ["job-1"])


class Http(unittest.TestCase):
    def make(self, reply=None, code=None):
        self.seen = []

        class Response:
            def __init__(self, body): self.body = body
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self, n=-1): return __import__("json").dumps(self.body).encode()

        def opener(request, timeout):
            self.seen.append(request)
            if code:
                raise urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b""))
            return Response(reply)

        return HttpPlatformPayments("http://127.0.0.1:8010/", "tok-secret", opener=opener)

    def test_requests_carry_the_token_in_the_header_only(self):
        client = self.make(reply={"provider_budget_paise": 5})
        client.order("j1")
        client.settle("j1", {"p": 5})
        client.refund("j1")
        get, settle, refund = self.seen
        self.assertEqual((get.method, get.full_url), ("GET", "http://127.0.0.1:8010/internal/payments/jobs/j1"))
        self.assertEqual(settle.data, b'{"payouts": {"p": 5}}')
        self.assertEqual(refund.full_url, "http://127.0.0.1:8010/internal/payments/jobs/j1/refund")
        for request in self.seen:
            self.assertEqual(request.get_header("X-internal-token"), "tok-secret")
            self.assertNotIn("tok-secret", request.full_url)

    def test_the_platforms_clean_ups_are_both_started_even_when_they_fail(self):
        both = [("POST", f"http://127.0.0.1:8010/internal/{name}/sweep") for name in ("distillations", "inference")]
        self.make().clean_up()
        self.assertEqual([(r.method, r.full_url) for r in self.seen], both)
        self.seen.clear()
        with self.assertLogs("ekido_coordinator.fiat_settlement", level="ERROR") as logs:
            self.make(code=500).clean_up()
        self.assertEqual([(r.method, r.full_url) for r in self.seen], both)
        self.assertNotIn("tok-secret", "".join(logs.output))

    def test_404_means_no_order_and_other_errors_name_only_the_status(self):
        with self.assertRaises(NoOrder):
            self.make(code=404).order("j")
        with self.assertRaises(RuntimeError) as caught:
            self.make(code=500).refund("j")
        self.assertIn("500", str(caught.exception))
        self.assertNotIn("tok-secret", str(caught.exception))
        with self.assertRaises(ValueError):
            HttpPlatformPayments("http://x", "")


if __name__ == "__main__":
    unittest.main()
