"""claude-code: plans through the user's own Claude Code CLI, headless.

Offline: a fake CLI (tests/claude_stream_stub.py) runs through sys.executable,
so the tests run on macOS, Linux and Windows. No real Claude Code runs.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from freefall.cli import _key_vendor
from freefall.config import Config
from freefall.providers import Frame, Message, ProviderError, claude_code, get_provider

STUB = str(Path(__file__).with_name("claude_stream_stub.py"))
MSGS = [Message("system", "SYSTEM PROMPT"), Message("user", "Task: open a new tab")]
FRAME = Frame(b"\xff\xd8jpeg", 64, 40, 0.0)


def provider(tmp_path: Path, mode: str = "ok", **kw) -> tuple[claude_code.ClaudeCodeProvider, Path]:
    log = tmp_path / f"log-{mode}.jsonl"
    argv = [sys.executable, STUB, str(log), mode]
    kw.setdefault("status_argv", [*argv, "auth", "status"])
    return claude_code.ClaudeCodeProvider("", workdir=str(tmp_path / "work"), argv=argv, **kw), log


def received(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


async def collect(p) -> str:
    return "".join([str(d) async for d in p.stream(MSGS, images=[FRAME])])


def run(coro):
    async def go():
        try:
            return await coro
        finally:
            await asyncio.sleep(0.05)
            await claude_code.close_all()

    return asyncio.run(go())


def test_streams_lines_and_sends_the_frame_over_stdin(tmp_path):
    p, log = provider(tmp_path)
    assert run(collect(p)) == 'click 10 20\ndone "ok"\n'
    msgs = received(log)
    user = next(m for m in msgs if m.get("type") == "user")["message"]["content"]
    assert user[0] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": FRAME.b64()}}
    assert "SYSTEM PROMPT" in user[-1]["text"] and "Task: open a new tab" in user[-1]["text"]
    assert p.timing.output_tokens == 12 and p.timing.first_token_at is not None
    assert p.timing.cache_read_tokens == 900 and p.timing.cache_creation_tokens == 30
    assert p.timing.duration_ms == 1234 and p.timing.duration_api_ms == 1100
    assert p.reported_model == "claude-stub-1"


def test_lockdown_and_sign_in_are_proven_before_the_screen_is_sent(tmp_path):
    p, log = provider(tmp_path)
    run(collect(p))
    first = received(log)
    kinds = [m.get("request", {}).get("subtype") or m.get("type") for m in first if "pid" not in m]
    assert kinds[:3] == ["initialize", "get_context_usage", "mcp_status"]
    assert kinds.index("user") > 2


@pytest.mark.parametrize(
    ("mode", "words"),
    [
        ("signedout", "not signed in"),
        ("mcp", "tools or MCP servers"),
        ("autherror", "not signed in"),
        ("initbad", "tools Freefall does not allow"),
        ("tooluse", "does not allow"),
    ],
)
def test_fails_closed(tmp_path, mode, words):
    p, log = provider(tmp_path, mode)
    with pytest.raises(ProviderError, match=words):
        run(collect(p))
    if mode in ("signedout", "mcp"):
        assert not any(m.get("type") == "user" for m in received(log)), "no screen was sent"


def test_a_process_waits_ready_for_the_next_step(tmp_path):
    p, log = provider(tmp_path)

    async def two():
        await p.warm()
        await asyncio.sleep(0.5)  # the standby starts and passes its checks
        await collect(p)
        await collect(p)

    run(two())
    msgs = received(log)
    pids = {m["pid"] for m in msgs if "pid" in m}
    users = [m for m in msgs if m.get("type") == "user"]
    assert len(users) == 2 and len(pids) >= 2, "each step gets its own process"


def test_reuse_turns_keeps_one_process(tmp_path):
    p, log = provider(tmp_path, reuse_turns=2)

    async def two():
        await collect(p)
        await collect(p)

    run(two())
    msgs = received(log)
    users_by_pid: dict[int, int] = {}
    pid = None
    for m in msgs:
        if "pid" in m:
            pid = m["pid"]
        elif m.get("type") == "user":
            users_by_pid[pid] = users_by_pid.get(pid, 0) + 1
    assert 2 in users_by_pid.values()


def test_a_cli_without_partial_messages_still_streams_its_text(tmp_path):
    p, _ = provider(tmp_path, "nopartial")
    assert run(collect(p)) == 'click 10 20\ndone "ok"\n'


def test_a_slow_step_times_out(tmp_path):
    p, _ = provider(tmp_path, "slow", turn_timeout_s=1)
    with pytest.raises(ProviderError, match="longer than"):
        run(collect(p))


def test_launch_line_is_locked_down():
    argv = claude_code.launch_argv("/opt/claude", "sonnet", "low")
    assert argv[:2] == ["/opt/claude", "-p"]
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert argv[argv.index("--mcp-config") + 1] == '{"mcpServers":{}}'
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv and "--disable-slash-commands" in argv
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--input-format") + 1] == "stream-json" and "--include-partial-messages" in argv
    assert argv[-4:] == ["--model", "sonnet", "--effort", "low"]
    with pytest.raises(ProviderError):
        claude_code.launch_argv("/opt/claude", "", "turbo")


def test_registered_keyless_and_without_a_model(tmp_path):
    assert _key_vendor("claude-code:") is None
    p = get_provider("claude-code:", Config(claude_code_bin="/nonexistent/claude", data_dir=str(tmp_path)))
    assert p.name == "claude-code:default" and p.claude_bin is None
    with pytest.raises(ProviderError, match="Claude Code"):
        p._launch()


def test_signed_in_comes_from_auth_status_not_the_init_account(tmp_path):
    # A real signed-in CLI reports tokenSource "none" (or none at all) in its
    # initialize reply; the stub does the same, and the step still runs.
    p, _ = provider(tmp_path)
    assert run(collect(p)) == 'click 10 20\ndone "ok"\n'


def test_auth_status_classification(tmp_path):
    ok = [sys.executable, STUB, str(tmp_path / "a.jsonl"), "ok", "auth", "status"]
    out = [sys.executable, STUB, str(tmp_path / "b.jsonl"), "signedout", "auth", "status"]
    assert claude_code.signed_in_issue(ok) is None
    assert "not signed in" in (claude_code.signed_in_issue(out) or "")
    assert "could not ask" in (claude_code.signed_in_issue([str(tmp_path / "missing")]) or "")


def test_the_cli_keeps_its_setup_token_but_never_an_api_key(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    env = claude_code.CLAUDE.env(sys.executable)
    assert "CLAUDE_CODE_OAUTH_TOKEN" in env and "ANTHROPIC_API_KEY" not in env
