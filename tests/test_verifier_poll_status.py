"""The monitor can tell when fewer than a quorum of verifiers are polling (ekido-internal#193)."""

try:  # job keys need a wrapper; see wrapper_setup.py
    import wrapper_setup  # noqa: F401
except ImportError:  # run as tests.<module> (the Postgres CI step)
    from tests import wrapper_setup  # noqa: F401
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from ekido_coordinator.main import Settings, create_app
from ekido_coordinator.quality_service import QuorumQuality

A, B, C = "0x" + "a" * 40, "0x" + "b" * 40, "0x" + "c" * 40


class PollStatus(unittest.TestCase):
    def test_counts_only_the_verifiers_that_polled_recently_and_names_none(self):
        quality = QuorumQuality({A, B, C}, 2)
        self.assertEqual(quality.poll_status(), {"quorum": 2, "verifiers": 3, "polled_recently": 0, "within_seconds": 300.0})
        with mock.patch("ekido_coordinator.quality_service.monotonic", return_value=1000.0):
            quality.claim(A)
            quality.claim(B)
        with mock.patch("ekido_coordinator.quality_service.monotonic", return_value=1100.0):
            self.assertEqual(quality.poll_status(300)["polled_recently"], 2)
        with mock.patch("ekido_coordinator.quality_service.monotonic", return_value=1400.0):
            self.assertEqual(quality.poll_status(300)["polled_recently"], 0)  # silent for more than five minutes
        self.assertNotIn(A, str(quality.poll_status()))

    def test_a_stranger_is_not_counted(self):
        quality = QuorumQuality({A, B}, 2)
        with self.assertRaises(PermissionError):
            quality.claim(C)
        self.assertEqual(quality.poll_status()["polled_recently"], 0)

    def test_the_route_answers_the_operator_and_does_not_gate_readiness(self):
        app = create_app(Settings(database_url="sqlite://", _env_file=None))
        client = TestClient(app, client=("127.0.0.1", 50000))
        answer = client.get("/verifiers/status", headers={"host": "127.0.0.1"})
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(set(answer.json()), {"quorum", "verifiers", "polled_recently", "within_seconds"})
        self.assertNotIn("verifiers", client.get("/readyz", headers={"host": "127.0.0.1"}).text.lower().replace("checks", ""))  # not a readiness check

    def test_it_is_not_a_public_path(self):
        from ekido_coordinator.api_guard import PUBLIC_READ_PATHS

        self.assertNotIn("/verifiers/status", PUBLIC_READ_PATHS)


if __name__ == "__main__":
    unittest.main()
