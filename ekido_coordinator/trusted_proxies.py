"""Resolve forwarded addresses for limits only. Never change the connection peer."""

from collections.abc import Iterable
from ipaddress import IPv4Address, IPv4Network, IPv6Address, IPv6Network, ip_address, ip_network

Networks = tuple[IPv4Network | IPv6Network, ...]


def parse_proxies(value: str) -> Networks:
    if not value:
        return ()
    networks = []
    for entry in value.split(","):
        try:
            entry = entry.strip()
            network = ip_network(entry)
            if not network.prefixlen or "%" in entry or ("/" in entry and not entry.partition("/")[2].isdigit()):
                raise ValueError
        except ValueError:
            raise ValueError(f"Invalid TRUSTED_PROXIES entry {entry!r}: expected an IP or CIDR, excluding /0") from None
        networks.append(network)
    return tuple(networks)


def _address(text: str) -> IPv4Address | IPv6Address:
    address = ip_address(text)
    return getattr(address, "ipv4_mapped", None) or address  # ::ffff:10.0.0.1 is 10.0.0.1


def proxy_client(peer: str, headers: Iterable[tuple[bytes, bytes]], networks: Networks) -> str:
    """The nearest address in X-Forwarded-For that is not one of our proxies, or `peer` if there is none to trust.

    Each proxy adds the address it saw on the right, so everything left of the first address that is not ours was
    written by the caller and can be forged. The walk stops there, and also at an entry that is not an address.
    """
    if not networks:
        return peer
    try:
        direct = _address(peer)
        if direct.is_loopback or not any(direct in network for network in networks):
            return peer
        entries = [part.strip() for key, value in headers if key.lower() == b"x-forwarded-for"
                   for part in value.decode("latin-1").split(",")]
        for entry in reversed(entries):
            if "%" in entry:
                return peer
            address = _address(entry)
            if not address.is_loopback and not any(address in network for network in networks):
                return str(address)
    except ValueError:
        pass
    return peer
