"""Tests for the ephemeral rate-limit proxy, setup-token injection, and pre-flight checks."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from claude_swap import cli, oauth, proxy, usage_rows
from claude_swap.session import SessionManager
from claude_swap.switcher import ClaudeAccountSwitcher


def _start_mock_upstream(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_proxy_forwards_headers_streams_sse_and_sniffs_429(tmp_path: Path):
    """Proxy streams SSE unbuffered and sniffs rate-limit headers on 200 and 429."""
    release_second_chunk = threading.Event()
    received_requests: list[tuple[str, str, bytes]] = []

    class UpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            cl = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(cl) if cl else b""
            received_requests.append((self.path, self.headers.get("X-Test", ""), body))

            if self.path == "/v1/messages?stream=true":
                self.send_response(200, "OK")
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("anthropic-ratelimit-unified-5h-utilization", "0.42")
                self.send_header("anthropic-ratelimit-unified-5h-reset", "2000000000")
                self.send_header("anthropic-ratelimit-unified-7d-utilization", "0.15")
                self.send_header("anthropic-ratelimit-unified-7d-reset", "2000500000")
                self.send_header("anthropic-ratelimit-unified-status", "allowed")
                self.end_headers()

                chunk1 = b"data: {\"type\":\"ping\"}\n\n"
                self.wfile.write(f"{len(chunk1):x}\r\n".encode("ascii") + chunk1 + b"\r\n")
                self.wfile.flush()

                # Wait until client confirms it received chunk1 before sending chunk2.
                release_second_chunk.wait(timeout=5.0)
                chunk2 = b"data: {\"type\":\"done\"}\n\n"
                self.wfile.write(f"{len(chunk2):x}\r\n".encode("ascii") + chunk2 + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return

            if self.path == "/v1/messages/429":
                err = b'{"error":{"type":"rate_limit_error"}}'
                self.send_response(429, "Too Many Requests")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.send_header("anthropic-ratelimit-unified-5h-utilization", "1.0")
                self.send_header("anthropic-ratelimit-unified-5h-reset", "2000003600")
                self.send_header("anthropic-ratelimit-unified-status", "rejected")
                self.end_headers()
                self.wfile.write(err)
                self.wfile.flush()
                return

    upstream, up_thread = _start_mock_upstream(UpstreamHandler)
    usage_path = proxy.usage_file_for_profile(tmp_path, "1")
    p = proxy.RateLimitProxy(
        usage_path,
        "1",
        upstream_host="127.0.0.1",
        upstream_port=upstream.server_address[1],
        use_https=False,
    )

    try:
        with p:
            assert p.port > 0
            # 1. Streaming SSE request: verify chunk1 arrives BEFORE chunk2 is released.
            conn = http.client.HTTPConnection("127.0.0.1", p.port, timeout=5.0)
            conn.request(
                "POST",
                "/v1/messages?stream=true",
                body=b'{"hello":"world"}',
                headers={"X-Test": "abc", "Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            line1 = resp.readline()
            assert b"ping" in line1
            release_second_chunk.set()
            rest = resp.read()
            assert b"done" in rest
            conn.close()

            assert received_requests[0] == (
                "/v1/messages?stream=true",
                "abc",
                b'{"hello":"world"}',
            )
            saved = json.loads(usage_path.read_text(encoding="utf-8"))
            assert saved["five_hour_utilization"] == 0.42
            assert saved["seven_day_utilization"] == 0.15
            assert saved["status"] == "allowed"
            assert isinstance(saved["updated_at"], float)

            # 2. HTTP 429 response: headers still sniffed and merged.
            conn429 = http.client.HTTPConnection("127.0.0.1", p.port, timeout=5.0)
            conn429.request("POST", "/v1/messages/429", body=b"{}")
            resp429 = conn429.getresponse()
            resp429.read()
            assert resp429.status == 429
            conn429.close()

            saved_after = json.loads(usage_path.read_text(encoding="utf-8"))
            assert saved_after["five_hour_utilization"] == 1.0
            assert saved_after["five_hour_reset"] == 2000003600.0
            assert saved_after["seven_day_utilization"] == 0.15  # preserved from prior response
            assert saved_after["status"] == "rejected"
    finally:
        upstream.shutdown()
        upstream.server_close()
        up_thread.join(timeout=2.0)


def test_load_proxy_usage_reset_logic(tmp_path: Path):
    """Reset timestamps >= now zero out utilization; future resets keep values."""
    usage_path = proxy.usage_file_for_profile(tmp_path, "1")
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text(
        json.dumps({
            "profile": "1",
            "five_hour_utilization": 0.88,
            "five_hour_reset": 1000.0,
            "seven_day_utilization": 0.45,
            "seven_day_reset": 2000.0,
            "status": "allowed_warning",
            "updated_at": 900.0,
        }),
        encoding="utf-8",
    )

    # Before both resets
    before = proxy.load_proxy_usage(tmp_path, "1", now=950.0)
    assert before is not None
    assert before["five_hour"]["pct"] == 88.0
    assert before["seven_day"]["pct"] == 45.0
    assert before["source"] == "proxy"

    # After 5h reset, before 7d reset
    mid = proxy.load_proxy_usage(tmp_path, "1", now=1000.0)
    assert mid is not None
    assert mid["five_hour"]["pct"] == 0.0
    assert mid["seven_day"]["pct"] == 45.0

    # After both resets
    after = proxy.load_proxy_usage(tmp_path, "1", now=2500.0)
    assert after is not None
    assert after["five_hour"]["pct"] == 0.0
    assert after["seven_day"]["pct"] == 0.0

    # usage_rows renders 0% instead of '?' when proxy window reset has passed
    with patch("claude_swap.usage_rows.time.time", return_value=2500.0):
        rows = usage_rows.build_usage_rows(after)
    assert [r.pct for r in rows] == [0.0, 0.0]
    assert all(r.kind == "window" for r in rows)


def test_setup_token_storage_status_and_check(tmp_path: Path, monkeypatch):
    """Setup-token attachment, proxy usage in status/check, and reset handling."""
    switcher = ClaudeAccountSwitcher(interactive=False)
    switcher.add_account_from_token(
        "sk-ant-oat01-test-token-1234",
        email="alice@example.com",
        slot=1,
        assume_yes=True,
    )
    assert switcher.get_setup_token("1") == "sk-ant-oat01-test-token-1234"

    # Attach/clear works on any profile without touching its OAuth credential
    switcher.set_setup_token("1", "sk-ant-oat01-override-5678")
    assert switcher.get_setup_token("1") == "sk-ant-oat01-override-5678"
    switcher.set_setup_token("1", None)
    assert switcher.get_setup_token("1") == "sk-ant-oat01-test-token-1234"

    # Write local proxy usage state above 85%
    now = time.time()
    usage_path = proxy.usage_file_for_profile(switcher.backup_dir, "1")
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text(
        json.dumps({
            "profile": "1",
            "five_hour_utilization": 0.91,
            "five_hour_reset": now + 3600.0,
            "seven_day_utilization": 0.40,
            "seven_day_reset": now + 86400.0,
            "status": "allowed_warning",
            "updated_at": now - 5.0,
        }),
        encoding="utf-8",
    )

    # _collect_usage_entries reads local proxy JSON instead of returning setup-token error
    creds, _ = switcher._read_account_credentials_ex("1", "alice@example.com")
    entries = switcher._collect_usage_entries(
        [(1, "alice@example.com", "", "", False, creds or "", "")]
    )
    assert entries["1"].last_error is None
    assert entries["1"].last_good is not None
    assert entries["1"].last_good["five_hour"]["pct"] == 91.0

    # check_usage_threshold flags >= 85%
    res_high = switcher.check_usage_threshold("1", threshold=0.85, now=now)
    assert res_high["ok"] is False
    assert len(res_high["exceeded"]) == 1
    assert res_high["exceeded"][0]["window"] == "5h"
    assert res_high["exceeded"][0]["pct"] == 91.0

    # After 5h reset, check_usage_threshold passes (5h is 0.0%, 7d is 40.0%)
    res_reset = switcher.check_usage_threshold("1", threshold=0.85, now=now + 4000.0)
    assert res_reset["ok"] is True
    assert res_reset["five_hour"]["pct"] == 0.0
    assert res_reset["seven_day"]["pct"] == 40.0


def test_cswap_check_cli_exit_codes(tmp_path: Path, monkeypatch, capsys):
    """`cswap check` exits 1 when over threshold and 0 when below."""
    switcher = ClaudeAccountSwitcher(interactive=False)
    switcher.add_account_from_token(
        "sk-ant-oat01-cli-check-token",
        email="bob@example.com",
        slot=1,
        assume_yes=True,
    )
    now = time.time()
    usage_path = proxy.usage_file_for_profile(switcher.backup_dir, "1")
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text(
        json.dumps({
            "profile": "1",
            "five_hour_utilization": 0.90,
            "five_hour_reset": now + 1800.0,
            "seven_day_utilization": 0.20,
            "seven_day_reset": now + 86400.0,
            "status": "allowed_warning",
            "updated_at": now,
        }),
        encoding="utf-8",
    )

    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["cswap", "check", "1", "--json"])
    with pytest.raises(SystemExit) as exc_fail:
        cli.main()
    assert exc_fail.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["exceeded"][0]["window"] == "5h"

    monkeypatch.setattr(sys, "argv", ["cswap", "check", "1", "--threshold", "0.95", "--json"])
    with pytest.raises(SystemExit) as exc_ok:
        cli.main()
    assert exc_ok.value.code == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["ok"] is True


def test_session_run_starts_proxy_sets_env_and_cleans_up(tmp_path: Path, monkeypatch):
    """SessionManager.run injects CLAUDE_CODE_OAUTH_TOKEN + ANTHROPIC_BASE_URL and cleans up proxy."""
    switcher = ClaudeAccountSwitcher(interactive=False)
    switcher.add_account_from_token(
        "sk-ant-oat01-session-token",
        email="carol@example.com",
        slot=1,
        assume_yes=True,
    )
    mgr = SessionManager(switcher)

    captured_env: dict[str, str] = {}
    stopped_proxies: list[proxy.RateLimitProxy] = []
    orig_stop = proxy.RateLimitProxy.stop

    def _tracked_stop(self):
        stopped_proxies.append(self)
        orig_stop(self)

    class FakeProc:
        def __init__(self, argv, env):
            captured_env.update(env)
            # Verify proxy is alive while claude is running
            with urllib.request.urlopen(env["ANTHROPIC_BASE_URL"], timeout=2.0):
                pass

        def poll(self):
            return None

        def wait(self):
            return 0

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    monkeypatch.setattr(mgr, "setup_session", lambda *a, **kw: (tmp_path / "sess", "1", "carol@example.com"))
    monkeypatch.setattr(proxy.RateLimitProxy, "stop", _tracked_stop)

    # Make the proxy hit a closed port or handle connection check cleanly:
    # We test FakeProc checking env vars + proxy liveness via socket connect.
    import socket

    class SocketCheckProc:
        def __init__(self, argv, env):
            captured_env.update(env)
            host_port = env["ANTHROPIC_BASE_URL"].removeprefix("http://")
            host, port_s = host_port.split(":")
            with socket.create_connection((host, int(port_s)), timeout=2.0):
                pass

        def poll(self):
            return None

        def wait(self):
            return 7

    monkeypatch.setattr(subprocess, "Popen", SocketCheckProc)

    with pytest.raises(SystemExit) as exc:
        mgr.run("1", ["--version"])

    assert exc.value.code == 7
    assert captured_env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-session-token"
    assert captured_env["CSWAP_PROFILE_SLOT"] == "1"
    assert captured_env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
    assert len(stopped_proxies) == 1


def test_statusline_hook_records_usage_and_silently_ignores_invalid(
    tmp_path: Path, monkeypatch, capsys
):
    """`cswap statusline-hook` writes rate_limits to usage/<slot>.json without stdout."""
    import io

    switcher = ClaudeAccountSwitcher(interactive=False)
    switcher.add_account_from_token(
        "sk-ant-oat01-statusline-token",
        email="dave@example.com",
        slot=1,
        assume_yes=True,
    )
    capsys.readouterr()

    payload = json.dumps({
        "rate_limits": {
            "five_hour": {"used_percentage": 4, "resets_at": 1796703600},
            "seven_day": {"used_percentage": 31, "resets_at": 1796817600},
        }
    })
    monkeypatch.setenv("CSWAP_PROFILE_SLOT", "1")
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    monkeypatch.setattr(sys, "argv", ["cswap", "statusline-hook"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""

    saved = json.loads(
        proxy.usage_file_for_profile(switcher.backup_dir, "1").read_text(encoding="utf-8")
    )
    assert saved["five_hour_utilization"] == 0.04
    assert saved["five_hour_reset"] == 1796703600.0
    assert saved["seven_day_utilization"] == 0.31
    assert saved["seven_day_reset"] == 1796817600.0

    # Invalid JSON / empty stdin exits 0 silently
    monkeypatch.setattr(sys, "stdin", io.StringIO("not-json"))
    monkeypatch.setattr(sys, "argv", ["cswap", "statusline-hook"])
    with pytest.raises(SystemExit) as exc2:
        cli.main()
    assert exc2.value.code == 0
    assert capsys.readouterr().out == ""
