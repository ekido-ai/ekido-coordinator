try:
    import wrapper_setup  # noqa: F401
except ImportError:
    from tests import wrapper_setup  # noqa: F401
import unittest

from starlette.requests import Request

from ekido_coordinator.rate_limit import client_key
from ekido_coordinator.trusted_proxies import parse_proxies, proxy_client


class TrustedProxies(unittest.TestCase):
    def resolve(self, *lines, peer="10.0.0.1", setting="10.0.0.0/24, 2001:db8::1"):
        headers = [(b"x-forwarded-for", line.encode()) for line in lines]
        return proxy_client(peer, headers, parse_proxies(setting))

    def test_default_and_untrusted(self):
        self.assertEqual(self.resolve("192.0.2.1", setting=""), "10.0.0.1")
        self.assertEqual(self.resolve("192.0.2.1", peer="10.0.1.1"), "10.0.1.1")

    def test_trusted_chain(self):
        self.assertEqual(self.resolve("192.0.2.1"), "192.0.2.1")
        self.assertEqual(self.resolve("192.0.2.2, 192.0.2.1", "10.0.0.2, ::1"), "192.0.2.1")
        self.assertEqual(self.resolve("192.0.2.2, 10.0.0.2"), "192.0.2.2")  # two of our proxies in a row
        self.assertEqual(self.resolve("6.6.6.6, 192.0.2.2, 10.0.0.2"), "192.0.2.2")  # the caller forged the leftmost
        self.assertEqual(self.resolve("192.0.2.1", peer="::ffff:10.0.0.1"), "192.0.2.1")

    def test_malformed(self):
        self.assertEqual(self.resolve("192.0.2.1, bad"), "10.0.0.1")  # nothing left of a bad entry is trusted
        self.assertEqual(self.resolve("bad, 192.0.2.1"), "192.0.2.1")
        self.assertEqual(self.resolve("bad, , ::1"), "10.0.0.1")
        self.assertEqual(self.resolve(), "10.0.0.1")

    def test_ipv6(self):
        self.assertEqual(self.resolve("2001:db8::2", peer="2001:db8::1"), "2001:db8::2")

    def test_limit_address_across_header_lines(self):
        proxies = parse_proxies("10.0.0.0/24")
        scope = {"type": "http", "client": ("10.0.0.1", 1234),
                 "headers": [(b"x-forwarded-for", b"192.0.2.2"), (b"x-forwarded-for", b"192.0.2.1, 10.0.0.2")]}
        from ekido_coordinator.main import caller_ip

        self.assertEqual(caller_ip(Request(scope), proxies), "192.0.2.1")
        self.assertEqual(client_key(scope, proxies), "192.0.2.1")

    def test_startup_rejects_invalid_network(self):
        from ekido_coordinator.main import Settings, create_app

        with self.assertRaisesRegex(ValueError, "TRUSTED_PROXIES"):
            create_app(Settings(_env_file=None, trusted_proxies="::/0"))

    def test_invalid(self):
        for value in ("bad", "10.0.0.1,", "10.0.0.1/33", "0.0.0.0/0", "::/0"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "TRUSTED_PROXIES"):
                parse_proxies(value)
