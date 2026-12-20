"""gemini-cli: plans through the user's own Gemini CLI in ACP mode.

Offline: a fake agent (tests/gemini_acp_stub.py) runs through sys.executable,
so the same tests run on macOS, Linux and Windows. No real Gemini CLI runs and
nothing leaves the computer.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from freefall.cli import _key_vendor
from freefall.config import Config
from freefall.providers import Frame, Message, ProviderError, get_provider, gemini_cli, plan_cli

STUB = str(Path(__file__).with_name("gemini_acp_stub.py"))
MSGS = [Message("system", "SYSTEM PROMPT"), Message("user", "Task: open a new tab")]
FRAME = Frame(b"\xff\xd8jpeg", 64, 40, 0.0)


def provider(tmp_path: Path, mode: str = "ok", **kw) -> tuple[gemini_cli.GeminiCLIProvider, Path]:
    log = tmp_path / f"log-{mode}.jsonl"
    argv = [sys.executable, STUB, str(log), mode]
    p = gemini_cli.GeminiCLIProvider("", workdir=str(tmp_path / "work"), argv=argv, **kw)
    p._env = None  # ProcessTransport's own trimmed environment
    return p, log


def received(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


async def collect(p, images=(FRAME,)) -> str:
    out = []
    async for d in p.stream(MSGS, images=images):
        out.append(str(d))
    return "".join(out)


def run(coro):
    async def go():
        try:
            return await coro
        finally:
            await asyncio.sleep(0.05)  # let fire-and-forget session/close reach the stub
            await gemini_cli.close_all()

    return asyncio.run(go())


def test_streams_lines_and_sends_the_frame_inline(tmp_path):
    p, log = provider(tmp_path)
    assert run(collect(p)) == 'click 10 20\ndone "ok"\n'
    msgs = received(log)
    init = next(m for m in msgs if m.get("method") == "initialize")["params"]
    assert init["clientCapabilities"] == {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False}
    new = next(m for m in msgs if m.get("method") == "session/new")["params"]
    assert new["mcpServers"] == [] and Path(new["cwd"]).name == "work"
    blocks = next(m for m in msgs if m.get("method") == "session/prompt")["params"]["prompt"]
    assert blocks[0] == {"type": "image", "mimeType": "image/jpeg", "data": FRAME.b64()}
    assert blocks[-1]["type"] == "text"
    assert blocks[-1]["text"].startswith(gemini_cli.PREAMBLE) and "SYSTEM PROMPT" in blocks[-1]["text"]
    assert "Task: open a new tab" in blocks[-1]["text"]
    assert any(m.get("method") == "session/close" for m in msgs), "the step's session is closed afterwards"
    assert p.timing.first_token_at is not None


def test_one_process_serves_every_step_with_a_fresh_session(tmp_path):
    p, log = provider(tmp_path)

    async def two():
        await collect(p)
        await collect(p)

    run(two())
    msgs = received(log)
    assert sum(1 for m in msgs if "argv" in m) == 1, "one process for both steps"
    assert sum(1 for m in msgs if m.get("method") == "initialize") == 1
    assert [m["params"]["sessionId"] for m in msgs if m.get("method") == "session/prompt"] == ["s1", "s2"]


def test_warm_starts_the_cli_without_a_session(tmp_path):
    p, log = provider(tmp_path)

    async def go():
        await p.warm()
        await asyncio.sleep(0.05)

    run(go())
    methods = [m.get("method") for m in received(log) if "method" in m]
    assert methods == ["initialize"], "nothing about the screen is sent by warm()"


@pytest.mark.parametrize("mode", ["tool", "permission", "fsread"])
def test_any_tool_or_agent_request_stops_the_step(tmp_path, mode):
    p, log = provider(tmp_path, mode)
    with pytest.raises(ProviderError, match="does not allow"):
        run(collect(p))
    msgs = received(log)
    assert any(m.get("method") == "session/cancel" for m in msgs), "the session is cancelled"
    if mode == "permission":
        assert {"jsonrpc": "2.0", "id": 900, "result": {"outcome": {"outcome": "cancelled"}}} in msgs
    if mode == "fsread":
        reply = next(m for m in msgs if m.get("id") == 901 and "method" not in m)
        assert reply["error"]["code"] == -32601


def test_signed_out_says_how_to_sign_in(tmp_path):
    p, _ = provider(tmp_path, "auth")
    with pytest.raises(ProviderError) as e:
        run(collect(p))
    assert "not signed in" in str(e.value) and "Sign in with Google" in str(e.value)


def test_a_cli_without_image_input_is_refused_before_any_session(tmp_path):
    p, log = provider(tmp_path, "noimage")
    with pytest.raises(ProviderError, match="images"):
        run(collect(p))
    assert not any(m.get("method") == "session/new" for m in received(log))


def test_a_crash_mid_step_is_an_error_not_a_hang(tmp_path):
    p, _ = provider(tmp_path, "crash", turn_timeout_s=10)
    with pytest.raises(ProviderError, match="stopped"):
        run(collect(p))


def test_a_slow_step_times_out_and_cancels(tmp_path):
    p, log = provider(tmp_path, "slow", turn_timeout_s=1)
    with pytest.raises(ProviderError, match="longer than"):
        run(collect(p))
    assert any(m.get("method") == "session/cancel" for m in received(log))


def test_launch_line_is_locked_down(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_cli, "system_settings_path", lambda: tmp_path / "no-system-settings.json")
    policy, settings = gemini_cli.write_lockdown(tmp_path / "w")
    assert 'toolName = "*"' in policy.read_text(encoding="utf-8") and 'decision = "deny"' in policy.read_text(
        encoding="utf-8"
    )
    assert settings is not None and json.loads(settings.read_text(encoding="utf-8"))["hooksConfig"] == {
        "enabled": False
    }
    argv = gemini_cli.launch_argv("/opt/gemini", "gemini-3.6-flash", policy)
    assert argv[:2] == ["/opt/gemini", "--acp"]
    assert argv[argv.index("--policy") + 1] == str(policy)
    assert argv[argv.index("--extensions") + 1] == "none"
    assert argv[argv.index("--allowed-mcp-server-names") + 1] == gemini_cli.NO_SUCH_MCP_SERVER
    assert argv[-2:] == ["--model", "gemini-3.6-flash"]


def test_an_admins_system_settings_are_never_replaced(tmp_path, monkeypatch):
    admin = tmp_path / "admin-settings.json"
    admin.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(gemini_cli, "system_settings_path", lambda: admin)
    _, settings = gemini_cli.write_lockdown(tmp_path / "w")
    assert settings is None


def test_model_names_with_shell_characters_are_refused():
    with pytest.raises(ProviderError):
        gemini_cli.GeminiCLIProvider("flash & calc.exe")


def test_registered_keyless_and_without_a_model(tmp_path):
    assert _key_vendor("gemini-cli:") is None and _key_vendor("gemini-cli:gemini-3.6-flash") is None
    p = get_provider("gemini-cli:", Config(gemini_cli_bin="/nonexistent/gemini", data_dir=str(tmp_path)))
    assert p.name == "gemini-cli:default" and p.gemini_bin is None and p.coordinate_space == "pixels"
    with pytest.raises(ProviderError, match="Gemini CLI") as e:
        p._launch()
    assert "Sign in with Google" in str(e.value) or "ownership" in str(e.value)


def test_child_environment_has_no_api_keys(tmp_path):
    env = {
        "HOME": str(tmp_path),
        "PATH": "/usr/bin",
        "GEMINI_API_KEY": "secret-1",
        "GOOGLE_API_KEY": "secret-2",
        "OPENAI_API_KEY": "secret-3",
        "GOOGLE_CLOUD_PROJECT": "my-project",
    }
    out = plan_cli.child_env("/usr/bin/gemini", env, tmp_path, keep=gemini_cli.GEMINI.keep_env)
    assert "GEMINI_API_KEY" not in out and "GOOGLE_API_KEY" not in out and "OPENAI_API_KEY" not in out
    assert out["GOOGLE_CLOUD_PROJECT"] == "my-project"
