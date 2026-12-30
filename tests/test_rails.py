"""A job paid in rupees and a job paid from an escrow share one Coordinator without touching each other (rails.py)."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import copy
import unittest
from decimal import Decimal

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ekido_coordinator import jobs
from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.models import Job
from ekido_coordinator.rails import FIAT, chain_only, fiat_creation_problem, fiat_rail_enabled, is_fiat

try:
    from test_api import BODY, local_client
except ImportError:  # run as tests.<module>
    from tests.test_api import BODY, local_client

PLATFORM = {"platform_url": "http://127.0.0.1:8010", "platform_internal_token": "t" * 32}


def build(**extra):
    base = dict(database_url="sqlite://", demo_mode=True, _env_file=None)
    base.update(extra)
    app = create_app(Settings(**base))
    return app, local_client(app)


def rupee(**over):
    return dict(copy.deepcopy(BODY), payment_rail="fiat", **over)


class WithApp(unittest.TestCase):
    def make(self, **extra):
        app, client = build(**extra)
        self.addCleanup(app.state.engine.dispose)
        return app, client


class Rules(unittest.TestCase):
    def test_the_rail_is_on_only_when_both_platform_settings_are_set(self):
        self.assertTrue(fiat_rail_enabled("http://p", "tok"))
        self.assertFalse(fiat_rail_enabled("http://p", ""))
        self.assertFalse(fiat_rail_enabled("", "tok"))

    def test_a_rupee_job_is_refused_without_the_rail_and_when_it_mixes_rails(self):
        self.assertIn("needs the Platform rail", fiat_creation_problem(rail_enabled=False, wallet_fields=False, signed_terms=False))
        self.assertIn("not both", fiat_creation_problem(rail_enabled=True, wallet_fields=True, signed_terms=False))
        self.assertIn("not both", fiat_creation_problem(rail_enabled=True, wallet_fields=False, signed_terms=True))
        self.assertIsNone(fiat_creation_problem(rail_enabled=True, wallet_fields=False, signed_terms=False))


class Create(WithApp):
    def rail_of(self, app, job_id):
        with Session(app.state.engine) as session:
            return session.get(Job, job_id).payment_rail

    def test_a_rupee_job_is_created_and_remembers_its_rail(self):
        app, client = self.make(**PLATFORM)
        response = client.post("/jobs", json=rupee())
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(self.rail_of(app, response.json()["job_id"]), FIAT)

    def test_a_job_without_the_field_has_no_rail_as_before(self):
        app, client = self.make(**PLATFORM)
        response = client.post("/jobs", json=BODY)
        self.assertEqual(response.status_code, 201)
        self.assertIsNone(self.rail_of(app, response.json()["job_id"]))

    def test_the_rail_is_refused_on_a_server_without_the_platform_rail(self):
        _, client = self.make()
        response = client.post("/jobs", json=rupee())
        self.assertEqual(response.status_code, 422)
        self.assertIn("needs the Platform rail", response.json()["detail"])

    def test_a_rupee_job_cannot_also_carry_wallet_fields_or_signed_terms(self):
        _, client = self.make(**PLATFORM)
        self.assertEqual(client.post("/jobs", json=rupee(job_id="0x" + "1" * 64)).status_code, 422)
        with_terms = rupee()
        with_terms["workload"]["provider_terms"] = []
        self.assertEqual(client.post("/jobs", json=with_terms).status_code, 422)

    def test_only_fiat_is_a_known_rail(self):
        _, client = self.make(**PLATFORM)
        self.assertEqual(client.post("/jobs", json=dict(BODY, payment_rail="crypto")).status_code, 422)

    def test_a_chain_fee_the_rupee_job_does_not_carry_does_not_refuse_it(self):
        # A server with an escrow also sets protocol_fee_bps; a rupee spec has no protocol_fee, and a chain spec without it is still refused.
        _, client = self.make(protocol_fee_bps=500, protocol_fee_recipient="0x" + "2" * 40, **PLATFORM)
        self.assertEqual(client.post("/jobs", json=rupee()).status_code, 201)
        refused = client.post("/jobs", json=BODY)
        self.assertEqual(refused.status_code, 422)
        self.assertIn("protocol_fee", str(refused.json()))


class PublicJobs(WithApp):
    def test_the_public_list_leaves_rupee_jobs_out_but_their_own_page_still_works(self):
        app, local = self.make(public_read=True, api_token="operator", **PLATFORM)
        public = TestClient(app, client=("192.0.2.1", 50000))
        chain = local.post("/jobs", json=BODY).json()["job_id"]
        fiat = local.post("/jobs", json=rupee()).json()["job_id"]  # the newest, so limit=1 would show it
        self.assertEqual([j["job_id"] for j in public.get("/jobs?limit=1").json()], [chain])
        self.assertEqual({j["job_id"] for j in public.get("/jobs", headers={"Authorization": "Bearer operator"}).json()}, {chain, fiat})
        self.assertEqual({j["job_id"] for j in local.get("/jobs").json()}, {chain, fiat})
        # The budget's field is called budget_usdc for both, so each job says which money it means.
        self.assertEqual({j["job_id"]: j["payment_rail"] for j in local.get("/jobs").json()}, {chain: "usdc", fiat: "fiat"})
        self.assertEqual([local.get(f"/jobs/{i}").json()["payment_rail"] for i in (chain, fiat)], ["usdc", "fiat"])
        self.assertEqual(public.get(f"/jobs/{fiat}").status_code, 200)  # the live panel on the customer's page


class Activate(WithApp):
    def test_a_rupee_job_starts_where_a_chain_job_with_no_settlement_is_still_refused(self):
        # A public chain with an RPC but no working settlement: the chain job must stay refused (the existing guard), the rupee job must not.
        _, client = self.make(chain_id=84532, rpc_url="http://127.0.0.1:1", **PLATFORM)
        chain_job = client.post("/jobs", json=BODY).json()["job_id"]
        rupee_job = client.post("/jobs", json=rupee()).json()["job_id"]
        refused = client.post(f"/jobs/{chain_job}/activate")
        self.assertEqual(refused.status_code, 409)
        self.assertIn("settlement verification is not configured", refused.json()["detail"])
        started = client.post(f"/jobs/{rupee_job}/activate")
        self.assertEqual(started.status_code, 200, started.text)


class ChainOnly(WithApp):
    def setUp(self):
        self.app, _ = self.make(**PLATFORM)
        self.engine = self.app.state.engine
        with Session(self.engine) as session:
            self.fiat = jobs.create_job(session, spec={"a": 1}, policy={}, budget=Decimal("1"), deadline_seconds=60, payment_rail=FIAT).id
            self.chain = jobs.create_job(session, spec={"a": 2}, policy={}, budget=Decimal("1"), deadline_seconds=60).id
            session.commit()
        self.calls = []

    def hook(self, job_id, *rest):
        self.calls.append((job_id, rest))
        return "ran"

    def test_a_chain_step_skips_a_rupee_job_and_runs_for_a_chain_job(self):
        guarded = chain_only(self.engine, self.hook)
        self.assertIsNone(guarded(self.fiat))
        self.assertEqual(self.calls, [])
        self.assertEqual(guarded(self.chain), "ran")
        self.assertEqual(self.calls, [(self.chain, ())])

    def test_extra_arguments_reach_the_chain_step(self):
        chain_only(self.engine, self.hook)(self.chain, 2, "hash")
        self.assertEqual(self.calls, [(self.chain, (2, "hash"))])

    def test_an_unknown_job_still_goes_to_the_chain_step_as_before(self):
        self.assertEqual(chain_only(self.engine, self.hook)("no-such-job"), "ran")

    def test_a_failing_chain_step_cannot_stop_the_rupee_settlement_after_it(self):
        def boom(job_id):
            raise RuntimeError("chain is down")

        finished = []
        guarded = chain_only(self.engine, boom)

        def on_job_finished(job_id):  # the shape of main.py: the chain step first, then the rupee settlement
            guarded(job_id)
            finished.append(job_id)

        on_job_finished(self.fiat)
        self.assertEqual(finished, [self.fiat])
        with self.assertRaises(RuntimeError):  # a chain job keeps its behaviour: the chain failure is raised, not swallowed
            on_job_finished(self.chain)

    def test_is_fiat(self):
        with Session(self.engine) as session:
            self.assertTrue(is_fiat(session.get(Job, self.fiat)))
            self.assertFalse(is_fiat(session.get(Job, self.chain)))
        self.assertFalse(is_fiat(None))


if __name__ == "__main__":
    unittest.main()
