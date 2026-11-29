"""The hosted coordinator says which startup check failed, and still never prints an environment value (ekido-internal#193)."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sepolia_coordinator as hosted  # noqa: E402
from ekido_coordinator.main import Settings  # noqa: E402

SECRET = "super-secret-rpc-token-123"


class StartupMessages(unittest.TestCase):
    def run_main(self, settings=None, error=None):
        with mock.patch.object(hosted, "Settings", side_effect=error) if error else mock.patch.object(hosted, "Settings", return_value=settings):
            with self.assertRaises(SystemExit) as caught:
                hosted.main()
        return str(caught.exception)

    def test_our_own_check_is_named(self):
        message = self.run_main(Settings(database_url="sqlite://", _env_file=None, chain_id=84532, rpc_url="https://x/" + SECRET, escrow_address="0x" + "1" * 40,
                                         coordinator_private_key="0x" + "2" * 64, api_token="t", demo_mode=False, open_api=False))
        self.assertIn("The coordinator requires a persistent database.", message)
        self.assertNotIn(SECRET, message)

    def test_each_early_check_has_its_own_sentence(self):
        base = dict(_env_file=None, chain_id=84532, demo_mode=False, open_api=False, database_url="postgresql://u:p@h/d")
        cases = {"Hosted Sepolia requires chain 84532": dict(chain_id=1),
                 "Configure the RPC, escrow, coordinator signer and operator token.": dict(),
                 "Configure at least two independent verifier wallets and a valid quorum.": dict(
                     rpc_url="https://x", escrow_address="0x" + "1" * 40, coordinator_private_key="0x" + "2" * 64, api_token="t",
                     verifier_addresses="0x" + "3" * 40, verifier_quorum=2)}
        for expected, change in cases.items():
            with self.subTest(expected):
                self.assertIn(expected, self.run_main(Settings(**{**base, **change})))

    def test_anything_else_stays_generic_and_prints_no_value(self):
        for error in (RuntimeError("could not connect to https://x/" + SECRET), ValueError("bad value " + SECRET)):
            with self.subTest(type(error).__name__):
                message = self.run_main(error=error)
                self.assertNotIn(SECRET, message)
                self.assertIn("Check the configured network", message)


if __name__ == "__main__":
    unittest.main()
