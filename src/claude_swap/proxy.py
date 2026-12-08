"""Ephemeral local HTTP reverse proxy for passive rate-limit header sniffing.

Setup-tokens (``sk-ant-oat01-...``) only carry the ``user:inference`` scope and
cannot query ``/api/oauth/usage``. When ``cswap run`` launches Claude Code with
a setup-token, it starts :class:`RateLimitProxy` on ``127.0.0.1:<ephemeral>``
and sets ``ANTHROPIC_BASE_URL`` to the proxy.

Every request is forwarded 1:1 to ``https://api.anthropic.com`` with unbuffered
chunk-by-chunk streaming (preserving SSE ``text/event-stream``). On every
response — including HTTP errors such as ``429`` — the proxy extracts
``anthropic-ratelimit-unified-*`` headers and atomically writes them to
``<backup_dir>/usage/<profile>.json``.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import ssl
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from claude_swap.fsutil import atomic_write_text

_logger = logging.getLogger(__name__)

DEFAULT_UPSTREAM_HOST = "api.anthropic.com"
DEFAULT_UPSTREAM_PORT = 443

_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
})


def _make_ssl_context() -> ssl.SSLContext:
    """Create an SSL context, preferring truststore when available."""
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def usage_dir(backup_dir: Path) -> Path:
    """Return the directory holding per-profile proxy usage JSON files."""
    return backup_dir / "usage"


def usage_file_for_profile(backup_dir: Path, profile_key: str) -> Path:
    """Return ``<backup_dir>/usage/<profile_key>.json``."""
    safe_key = "".join(
        ch if (ch.isascii() and (ch.isalnum() or ch in "._-")) else "_"
        for ch in str(profile_key)
    )
    return usage_dir(backup_dir) / f"{safe_key}.json"


def _parse_float(raw: Any) -> float | None:
    try:
        val = float(raw)
        if math.isfinite(val) and val >= 0:
            return val
    except (TypeError, ValueError):
        pass
    return None


def _get_header_ci(headers: Any, name: str) -> str | None:
    """Case-insensitive header lookup supporting dict and HTTPMessage."""
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val)
    target = name.lower()
    if hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).lower() == target:
                return str(v)
    return None


def extract_ratelimit_headers(headers: Any) -> dict[str, Any]:
    """Extract ``anthropic-ratelimit-unified-*`` fields from response headers."""
    result: dict[str, Any] = {}

    u5h = _parse_float(
        _get_header_ci(headers, "anthropic-ratelimit-unified-5h-utilization")
    )
    if u5h is not None:
        result["five_hour_utilization"] = u5h

    r5h = _parse_float(
        _get_header_ci(headers, "anthropic-ratelimit-unified-5h-reset")
    )
    if r5h is not None:
        result["five_hour_reset"] = r5h

    u7d = _parse_float(
        _get_header_ci(headers, "anthropic-ratelimit-unified-7d-utilization")
    )
    if u7d is not None:
        result["seven_day_utilization"] = u7d

    r7d = _parse_float(
        _get_header_ci(headers, "anthropic-ratelimit-unified-7d-reset")
    )
    if r7d is not None:
        result["seven_day_reset"] = r7d

    status = _get_header_ci(headers, "anthropic-ratelimit-unified-status")
    if status is not None and status.strip():
        result["status"] = status.strip()

    return result


def _write_usage_payload(
    usage_path: Path,
    profile_key: str,
    fields: dict[str, Any],
    now: float | None = None,
    lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Merge ``fields`` into ``usage_path`` and write atomically."""
    ts = time.time() if now is None else now

    def _write() -> dict[str, Any]:
        payload: dict[str, Any] = {}
        try:
            existing = json.loads(usage_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                payload.update(existing)
        except (OSError, json.JSONDecodeError):
            pass

        payload["profile"] = str(profile_key)
        payload.update(fields)
        payload["updated_at"] = ts

        usage_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(usage_path, json.dumps(payload, indent=2) + "\n")
        return payload

    if lock is not None:
        with lock:
            return _write()
    return _write()


def record_ratelimit_headers(
    usage_path: Path,
    profile_key: str,
    headers: Any,
    now: float | None = None,
    lock: threading.Lock | None = None,
) -> dict[str, Any] | None:
    """Persist extracted rate-limit headers atomically to ``usage_path``.

    Merges with any existing JSON at ``usage_path`` so responses that carry
    only a subset of headers do not erase previously recorded windows.
    Returns the written payload, or ``None`` if no rate-limit headers were
    present.
    """
    extracted = extract_ratelimit_headers(headers)
    if not extracted:
        return None
    return _write_usage_payload(usage_path, profile_key, extracted, now=now, lock=lock)


def record_statusline_usage(
    backup_dir: Path,
    profile_key: str,
    statusline_payload: dict[str, Any],
    now: float | None = None,
) -> dict[str, Any] | None:
    """Persist Claude Code ``statusLine`` ``rate_limits`` into ``usage/<profile>.json``.

    Expects the JSON shape Claude Code pipes to a ``statusLine`` command::

        {"rate_limits": {"five_hour": {"used_percentage": 4, "resets_at": ...},
                         "seven_day": {"used_percentage": 31, "resets_at": ...}}}

    Returns the written payload, or ``None`` if no usable ``rate_limits``
    fields are present.
    """
    if not isinstance(statusline_payload, dict):
        return None
    rate_limits = statusline_payload.get("rate_limits")
    if not isinstance(rate_limits, dict):
        return None

    fields: dict[str, Any] = {}
    for src_key, util_key, reset_key in (
        ("five_hour", "five_hour_utilization", "five_hour_reset"),
        ("seven_day", "seven_day_utilization", "seven_day_reset"),
    ):
        win = rate_limits.get(src_key)
        if not isinstance(win, dict):
            continue
        pct = _parse_float(win.get("used_percentage"))
        if pct is not None:
            fields[util_key] = round(pct / 100.0, 6)
        reset_ts = _parse_float(win.get("resets_at"))
        if reset_ts is not None:
            fields[reset_key] = reset_ts

    if not fields:
        return None

    return _write_usage_payload(
        usage_file_for_profile(backup_dir, profile_key),
        profile_key,
        fields,
        now=now,
    )


def _ts_to_iso(ts: float | None) -> str | None:
    if ts is None or not math.isfinite(ts) or ts <= 0:
        return None
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def load_proxy_usage(
    backup_dir: Path,
    profile_key: str,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Load local proxy usage state for ``profile_key`` and normalize it.

    Checks reset timestamps against ``now``:
    - If ``now >= five_hour_reset``, 5h utilization is reported as ``0.0``.
    - If ``now >= seven_day_reset``, 7d utilization is reported as ``0.0``.

    Returns a normalized usage dict compatible with ``UsageEntry.last_good``
    and ``usage_rows.build_usage_rows``, or ``None`` if no valid state exists.
    """
    path = usage_file_for_profile(backup_dir, profile_key)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None

    cur = time.time() if now is None else now
    usage: dict[str, Any] = {"source": "proxy"}

    r5h = _parse_float(raw.get("five_hour_reset"))
    u5h = _parse_float(raw.get("five_hour_utilization"))
    if u5h is not None or r5h is not None:
        if r5h is not None and cur >= r5h:
            pct_5h = 0.0
        elif u5h is not None:
            pct_5h = round(u5h * 100.0, 2)
        else:
            pct_5h = 0.0
        win_5h: dict[str, Any] = {"pct": pct_5h}
        iso_5h = _ts_to_iso(r5h)
        if iso_5h:
            win_5h["resets_at"] = iso_5h
        usage["five_hour"] = win_5h

    r7d = _parse_float(raw.get("seven_day_reset"))
    u7d = _parse_float(raw.get("seven_day_utilization"))
    if u7d is not None or r7d is not None:
        if r7d is not None and cur >= r7d:
            pct_7d = 0.0
        elif u7d is not None:
            pct_7d = round(u7d * 100.0, 2)
        else:
            pct_7d = 0.0
        win_7d: dict[str, Any] = {"pct": pct_7d}
        iso_7d = _ts_to_iso(r7d)
        if iso_7d:
            win_7d["resets_at"] = iso_7d
        usage["seven_day"] = win_7d

    if "five_hour" not in usage and "seven_day" not in usage:
        return None

    status = raw.get("status")
    if isinstance(status, str) and status:
        usage["status"] = status
        if status == "rejected":
            # Only surface rejected while the active reset hasn't passed.
            active_reset = r5h or r7d
            if active_reset is None or cur < active_reset:
                usage["rejected"] = {"resets_at": _ts_to_iso(active_reset)}

    updated_at = _parse_float(raw.get("updated_at"))
    if updated_at is not None:
        usage["updated_at"] = updated_at

    return usage


def _read_chunked_request_body(rfile: Any) -> bytes:
    """Decode a chunked HTTP request body."""
    parts: list[bytes] = []
    while True:
        line = rfile.readline()
        if not line:
            break
        size_str = line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        size = int(size_str, 16)
        if size == 0:
            # Consume trailing headers / final CRLF.
            while True:
                trailer = rfile.readline()
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        parts.append(rfile.read(size))
        rfile.readline()  # trailing CRLF after chunk data
    return b"".join(parts)


class RateLimitProxy:
    """Lightweight threaded HTTP reverse proxy that sniffs rate-limit headers."""

    def __init__(
        self,
        usage_path: Path,
        profile_key: str,
        *,
        upstream_host: str = DEFAULT_UPSTREAM_HOST,
        upstream_port: int = DEFAULT_UPSTREAM_PORT,
        use_https: bool = True,
        bind_host: str = "127.0.0.1",
        bind_port: int = 0,
        timeout: float = 300.0,
    ) -> None:
        self.usage_path = usage_path
        self.profile_key = str(profile_key)
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.use_https = use_https
        self.timeout = timeout
        self._write_lock = threading.Lock()
        self._ssl_context = _make_ssl_context() if use_https else None

        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def handle(self) -> None:
                try:
                    super().handle()
                except (ConnectionResetError, BrokenPipeError, TimeoutError):
                    pass

            def log_message(self, format: str, *args: Any) -> None:
                _logger.debug("proxy: " + format, *args)

            def _handle_proxy(self) -> None:
                # Read request body if present.
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    body: bytes | None = _read_chunked_request_body(self.rfile)
                else:
                    cl_raw = self.headers.get("Content-Length")
                    if cl_raw is not None:
                        try:
                            cl = int(cl_raw)
                        except ValueError:
                            cl = 0
                        body = self.rfile.read(cl) if cl > 0 else b""
                    else:
                        body = None

                # Build upstream headers.
                fwd_headers: dict[str, str] = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in _HOP_BY_HOP_HEADERS or kl == "host":
                        continue
                    if kl == "content-length" and "chunked" in te:
                        continue
                    fwd_headers[k] = v

                host_header = (
                    proxy.upstream_host
                    if (proxy.use_https and proxy.upstream_port == 443)
                    or (not proxy.use_https and proxy.upstream_port == 80)
                    else f"{proxy.upstream_host}:{proxy.upstream_port}"
                )
                fwd_headers["Host"] = host_header
                if body is not None and "chunked" in te:
                    fwd_headers["Content-Length"] = str(len(body))

                conn: http.client.HTTPConnection
                if proxy.use_https:
                    conn = http.client.HTTPSConnection(
                        proxy.upstream_host,
                        proxy.upstream_port,
                        timeout=proxy.timeout,
                        context=proxy._ssl_context,
                    )
                else:
                    conn = http.client.HTTPConnection(
                        proxy.upstream_host,
                        proxy.upstream_port,
                        timeout=proxy.timeout,
                    )

                try:
                    conn.request(self.command, self.path, body=body, headers=fwd_headers)
                    resp = conn.getresponse()

                    # Sniff rate-limit headers on every response (including 429).
                    try:
                        record_ratelimit_headers(
                            proxy.usage_path,
                            proxy.profile_key,
                            resp.headers,
                            lock=proxy._write_lock,
                        )
                    except OSError as exc:
                        _logger.warning("Failed to write proxy usage file: %s", exc)

                    self.send_response(resp.status, resp.reason)

                    resp_cl = resp.getheader("Content-Length")
                    no_body = self.command == "HEAD" or resp.status in (204, 304)
                    use_chunked = (not no_body) and (resp_cl is None)

                    for k, v in resp.getheaders():
                        kl = k.lower()
                        if kl in _HOP_BY_HOP_HEADERS:
                            continue
                        if use_chunked and kl == "content-length":
                            continue
                        self.send_header(k, v)

                    if use_chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    if no_body:
                        self.wfile.flush()
                        return

                    while True:
                        chunk = resp.read1(8192)
                        if not chunk:
                            break
                        if use_chunked:
                            self.wfile.write(
                                f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                            )
                        else:
                            self.wfile.write(chunk)
                        self.wfile.flush()

                    if use_chunked:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    _logger.warning("Proxy upstream error: %s", exc)
                    try:
                        msg = json.dumps({"error": "proxy_upstream_error", "detail": str(exc)}).encode("utf-8")
                        self.send_response(502, "Bad Gateway")
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(msg)))
                        self.end_headers()
                        self.wfile.write(msg)
                        self.wfile.flush()
                    except OSError:
                        pass
                finally:
                    conn.close()

            def do_GET(self) -> None:
                self._handle_proxy()

            def do_POST(self) -> None:
                self._handle_proxy()

            def do_PUT(self) -> None:
                self._handle_proxy()

            def do_PATCH(self) -> None:
                self._handle_proxy()

            def do_DELETE(self) -> None:
                self._handle_proxy()

            def do_HEAD(self) -> None:
                self._handle_proxy()

            def do_OPTIONS(self) -> None:
                self._handle_proxy()

        class _Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

            def handle_error(self, request: Any, client_address: Any) -> None:
                _logger.debug("proxy connection error from %s", client_address, exc_info=True)

        self._server = _Server((bind_host, bind_port), _Handler)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> RateLimitProxy:
        """Start the proxy server in a background daemon thread."""
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="cswap-ratelimit-proxy",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        """Shut down the proxy server and close its listening socket."""
        try:
            self._server.shutdown()
        finally:
            self._server.server_close()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                self._thread = None

    def __enter__(self) -> RateLimitProxy:
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()
