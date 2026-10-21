"""SSRF guard: only public http(s) hosts are allowed, redirects re-checked."""
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import requests

MAX_BYTES = 5 * 1024 * 1024
MAX_REDIRECTS = 3


def check_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only http(s) URLs are allowed.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443)
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve host: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise ValueError("URL resolves to a non-public address.")


def safe_get(url: str, headers: dict, timeout: int) -> bytes:
    """GET with per-hop SSRF checks, manual redirects and a size cap."""
    for _ in range(MAX_REDIRECTS + 1):
        check_public_url(url)
        with requests.get(
            url, headers=headers, timeout=timeout, stream=True, allow_redirects=False
        ) as resp:
            if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                if not location:
                    raise ValueError("Redirect without Location header.")
                url = urljoin(url, location)
                continue
            resp.raise_for_status()
            body = b""
            for chunk in resp.iter_content(65536):
                body += chunk
                if len(body) > MAX_BYTES:
                    raise ValueError("Response too large.")
            return body
    raise ValueError("Too many redirects.")
