"""Vet hosts that users ask the server to connect to (databases, model endpoints).

Link-local, cloud metadata, multicast, reserved and unspecified addresses are
always refused. Loopback and private networks (RFC 1918, IPv6 ULA, carrier-grade
NAT) are refused unless SYDA_ALLOW_PRIVATE_NETWORKS is true, the default, so a
self-hosted Studio can still reach databases and models on its own network.

A host is refused when ANY address it resolves to is refused, so a name that
mixes a public and an internal address cannot slip through.
"""

import asyncio
import ipaddress
import os
import socket
from urllib.parse import urlsplit

NOT_ALLOWED = "This address isn't allowed on this server."
UNRESOLVED = "Could not resolve this host name. Check it and try again."

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

# Instance metadata and host-agent endpoints that sit outside the link-local range.
_METADATA = {
    ipaddress.ip_address(address)
    for address in (
        "169.254.169.254", "169.254.170.2", "169.254.169.253",
        "fd00:ec2::254", "fd00:ec2::23",
        "100.100.100.200", "168.63.129.16", "192.0.0.192",
    )
}
_THIS_NETWORK = ipaddress.ip_network("0.0.0.0/8")
_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


LOOPBACK_HINT = (
    " Here localhost means the Syda server itself. If Studio runs in Docker and this service runs "
    "on the same computer, use host.docker.internal instead of localhost."
)


def loopback_hint(host_or_url: str | None) -> str:
    """A sentence to add to a connection error when the address is this server's own loopback."""
    value = (host_or_url or "").strip()
    host = (urlsplit(value).hostname if "://" in value else value.strip("[]")) or ""
    if host.lower() in ("localhost", "localhost.localdomain") or host.lower().endswith(".localhost"):
        return LOOPBACK_HINT
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return ""
    return LOOPBACK_HINT if address.is_loopback or address.is_unspecified else ""


class AddressNotAllowed(ValueError):
    """The host resolves to an address this server refuses to connect to."""

    def __init__(self, message: str = NOT_ALLOWED):
        super().__init__(message)


class HostUnresolvable(ValueError):
    def __init__(self, message: str = UNRESOLVED):
        super().__init__(message)


def private_networks_allowed() -> bool:
    return os.getenv("SYDA_ALLOW_PRIVATE_NETWORKS", "true").strip().lower() not in ("0", "false", "no", "off")


def _embedded_ipv4(address: IPAddress) -> IPAddress:
    """The IPv4 address hidden in mapped, NAT64, 6to4 and Teredo IPv6 forms."""
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped:
            return address.ipv4_mapped
        if address in _NAT64:
            return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
        if address.sixtofour:
            return address.sixtofour
        if address.teredo:
            return address.teredo[1]
    return address


def address_allowed(address: IPAddress, allow_private: bool | None = None) -> bool:
    if allow_private is None:
        allow_private = private_networks_allowed()
    if isinstance(address, ipaddress.IPv6Address) and address.scope_id:
        return False
    embedded = _embedded_ipv4(address)
    # Mapped and NAT64 addresses only ever reach the IPv4 address inside them.
    translated = isinstance(address, ipaddress.IPv6Address) and (address.ipv4_mapped or address in _NAT64)
    candidates = [embedded] if translated else list(dict.fromkeys([address, embedded]))
    for candidate in candidates:
        if (
            candidate in _METADATA
            or candidate.is_link_local
            or candidate.is_multicast
            or candidate.is_unspecified
            or (candidate.version == 4 and candidate in _THIS_NETWORK)
        ):
            return False
        if candidate.is_loopback:
            internal = True
        elif candidate.is_reserved:
            return False
        else:
            internal = candidate.is_private or candidate in _CGNAT or not candidate.is_global
        if internal and not allow_private:
            return False
    return True


def vet_host(host: str, port: int | None = None) -> list[str]:
    """Resolve ``host`` and return its addresses, or raise if any is refused.

    Callers that open the connection themselves should connect to one of the
    returned addresses, so a second DNS answer cannot swap in another target.
    """
    host = (host or "").strip().strip("[]")
    if not host:
        raise HostUnresolvable()
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError):
        raise HostUnresolvable() from None
    addresses: list[str] = []
    allow_private = private_networks_allowed()
    for *_, sockaddr in infos:
        text = str(sockaddr[0]).split("%", 1)[0]
        address = ipaddress.ip_address(text)
        if not address_allowed(address, allow_private) or (len(sockaddr) > 3 and sockaddr[3]):
            raise AddressNotAllowed()
        if text not in addresses:
            addresses.append(text)
    if not addresses:
        raise HostUnresolvable()
    return addresses


def vet_url(url: str) -> list[str]:
    parsed = urlsplit(url)
    if not parsed.hostname:
        raise HostUnresolvable()
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        raise HostUnresolvable() from None
    return vet_host(parsed.hostname, port)


async def vet_url_async(url: str) -> list[str]:
    return await asyncio.to_thread(vet_url, url)


class _VettingBackend:
    """An httpcore network backend that vets every host when it connects.

    It resolves and vets the host itself, then connects to a vetted address,
    so a second DNS answer (DNS rebinding) can't swap in an internal target.
    TLS still verifies the certificate against the original host name.
    """

    def __init__(self, inner, connect_error: type[Exception]):
        self._inner = inner
        self._connect_error = connect_error  # the matching httpcore package's ConnectError

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        import anyio

        try:
            addresses = await anyio.to_thread.run_sync(vet_host, host, port)
        except (AddressNotAllowed, HostUnresolvable) as error:
            raise self._connect_error(f"{host}: {error}") from None
        last_error: Exception | None = None
        for address in addresses:
            try:
                return await self._inner.connect_tcp(
                    address, port, timeout=timeout, local_address=local_address, socket_options=socket_options
                )
            except self._connect_error as error:
                last_error = error
        raise last_error or self._connect_error(f"Could not connect to {host}")

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise self._connect_error(NOT_ALLOWED)

    async def sleep(self, seconds):
        await self._inner.sleep(seconds)


def guarded_transport(httpx_module=None):
    """An async transport whose connections only reach vetted addresses.

    ``httpx_module`` is the httpx package the client uses (default ``httpx``;
    the Anthropic SDK ships its own copy, ``httpx2``).
    """
    import importlib

    if httpx_module is None:
        import httpx as httpx_module
    transport = httpx_module.AsyncHTTPTransport()
    pool = getattr(transport, "_pool", None)
    if pool is None or not hasattr(pool, "_network_backend"):
        # Fail closed if an httpx/httpcore upgrade moves these internals.
        raise RuntimeError("httpx transport internals changed; the address guard can't be installed.")
    core = importlib.import_module(type(pool).__module__.split(".")[0])
    pool._network_backend = _VettingBackend(pool._network_backend, core.ConnectError)
    return transport
