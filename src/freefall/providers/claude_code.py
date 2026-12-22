"""Claude Code provider: plans through the user's own Claude Code CLI.

`claude-code:` (or `claude-code:<model>`, e.g. `claude-code:sonnet`) runs the
official Claude Code CLI the user installed and signed in with, headless:
`claude -p --input-format stream-json --output-format stream-json`. Freefall
never reads, copies or reuses the CLI's OAuth tokens; the CLI signs in by
itself and Freefall only talks to it over stdio.

Read before you use it with a Claude Free, Pro, Max or Team plan: Anthropic's
terms limit plan sign-ins to ordinary use of Claude Code and Anthropic's own
apps, and say third-party products may not offer claude.ai login or plan rate
limits unless Anthropic approved them. Using this provider with a plan is the
user's own call; with `ANTHROPIC_API_KEY`-style billing use `anthropic:`
instead. This provider is not offered by onboarding.

Latency: a fresh CLI per step costs its start-up, so one process is started
ahead of time and waits on stdin (`warm()`, and again as soon as a step
begins). Each step uses one such process for one turn, so no history from
one step reaches the next (the brain sends the full context every step), and
its text streams into the line parser as it arrives. `reuse_turns > 1` keeps
a process for more steps (Claude then also sees the earlier steps).

Locked down, fail closed:

- `--tools ""` (no built-in tool), `--strict-mcp-config` with an empty MCP
  config, `--setting-sources ""` (no user or project settings, so no user
  hooks, permissions or plugins from settings), `--disable-slash-commands`,
  `--permission-mode dontAsk` and `--no-session-persistence`.
- Before a step, while the process waits, Freefall asks the CLI itself over
  stream-json control requests (no model call): it must be signed in, report
  no tool and no MCP tool in what it would send, and no MCP server, or it is
  stopped before anything about the screen is sent. The `system/init` event
  of the step is checked again (no tools, no MCP servers).
- Any tool use in the reply stops the step.
- The environment is trimmed (plan_cli.child_env): no ANTHROPIC_API_KEY or any
  other key reaches the CLI.

Frames go inline as base64 image blocks over stdin, never to disk.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from . import plan_cli
from .base import Delta, Frame, Message, ProviderError, StreamTiming, ToolSpec
from .plan_cli import CLISpec, ProcessTransport, Transport

CLAUDE = CLISpec(
    tool="Claude Code",
    binary="claude",
    plan="your Claude plan",
    bin_setting="claude_code_bin",
    bin_env="FREEFALL_CLAUDE_BIN",
    sign_in="Run `claude auth login` in a terminal and sign in.",
    install="Install it yourself (see code.claude.com).",
    # CLAUDE_CODE_OAUTH_TOKEN is how `claude setup-token` signs Claude Code in
    # (Windows users often set it as a user variable). Freefall never reads it;
    # it only stays in the official CLI's environment, as Claude Code needs it.
    keep_env=frozenset({"CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN"}),
)

SYSTEM_PROMPT = (
    "You are the planner inside Freefall, running through Claude Code with every tool turned off. "
    "Each message holds Freefall's instructions, the task and the current screenshot. Answer only with the "
    "command lines those instructions describe, one per line, and nothing else."
)
EFFORTS = {"", "low", "medium", "high", "xhigh", "max"}
TOOL_BLOCKS = {"tool_use", "server_tool_use", "mcp_tool_use"}


def launch_argv(claude: str, model: str = "", effort: str = "low") -> list[str]:
    argv = [
        claude,
        "-p",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--permission-mode",
        "dontAsk",
        "--system-prompt",
        SYSTEM_PROMPT,
    ]
    if model:
        argv += ["--model", plan_cli.checked_model(model, "Claude Code")]
    if effort:
        if effort not in EFFORTS:
            raise ProviderError(f"claude_code_effort must be one of {', '.join(sorted(EFFORTS - {''}))}")
        argv += ["--effort", effort]
    return argv


def check_init(msg: dict | None) -> None:
    """The CLI's own report of what it loaded: no tool and no MCP server, or stop."""
    if not isinstance(msg, dict) or msg.get("type") != "system" or msg.get("subtype") != "init":
        raise ProviderError("Claude Code did not report its tools before the step, so Freefall stopped it")
    tools, servers = msg.get("tools"), msg.get("mcp_servers")
    if tools != [] or servers != []:
        names = [*(tools or []), *[s.get("name", "?") for s in (servers or []) if isinstance(s, dict)]]
        raise ProviderError(
            f"Claude Code started with tools Freefall does not allow ({', '.join(map(str, names))[:200]}); "
            "update Claude Code, or check your managed settings"
        )


def error_words(text: str, kind: str = "") -> str:
    low = f"{kind} {text}".lower()
    if "authentication" in low or "not logged in" in low or "/login" in low or "oauth" in low:
        return f"Claude Code is not signed in ({text[:200]}). {CLAUDE.sign_in}"
    return f"Claude Code error: {text[:300]}"


def user_message(messages: Sequence[Message], images: Sequence[Frame]) -> dict:
    system, text = plan_cli.prompt_text(messages)
    content: list[dict] = []
    for f in images:
        mime, data = plan_cli.frame_media(f)
        content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
    body = f"{system}\n\n---\n\n{text}" if system else text
    content.append({"type": "text", "text": body})
    return {"type": "user", "message": {"role": "user", "content": content}}


def signed_in_issue(status_argv: list[str]) -> str | None:
    """Why Claude Code is not signed in, by its own `claude auth status`
    (`loggedIn`), or None. The `account` in the stream-json initialize reply
    cannot tell: a claude.ai sign-in has no tokenSource there and a
    `claude setup-token` sign-in reports "none". The output is classified and
    dropped (it holds the account's email)."""
    done = plan_cli.run_cli(status_argv, timeout=15, keep=CLAUDE.keep_env)
    if done is None:
        return f"Freefall could not ask Claude Code whether it is signed in. {CLAUDE.sign_in}"
    out = done.stdout or ""
    start, end = out.find("{"), out.rfind("}")
    try:
        data = json.loads(out[start : end + 1]) if 0 <= start < end else None
    except ValueError:
        data = None
    if done.returncode == 0 and isinstance(data, dict) and data.get("loggedIn") is True:
        return None
    return f"Claude Code is not signed in. {CLAUDE.sign_in}"


def check_prepared(usage: Any, mcp: Any) -> None:
    """Before any screen is sent: the CLI's own report shows no tool and no
    MCP server in what it would send to the model."""
    usage = usage if isinstance(usage, dict) else {}
    tool_tokens = [
        c.get("name")
        for c in usage.get("categories") or []
        if isinstance(c, dict) and "tool" in str(c.get("name", "")).lower() and c.get("tokens")
    ]
    servers = (mcp or {}).get("mcpServers") if isinstance(mcp, dict) else None
    if usage.get("mcpTools") != [] or tool_tokens or servers != []:
        raise ProviderError(
            "Claude Code would send tools or MCP servers with the screen, so Freefall will not use it "
            "(check your managed settings, or update Claude Code)"
        )


class ClaudeProcess:
    """One headless Claude Code, started ahead of time and waiting on stdin."""

    def __init__(self, transport: Transport):
        self.t = transport
        self.turns = 0
        self.checked = False
        self.model: str | None = None  # from the CLI's init event
        self._rid = 0

    async def control(self, subtype: str, timeout: float = 30) -> Any:
        """One stream-json control request (no model call), its response body."""
        self._rid += 1
        rid = f"freefall-{self._rid}"
        await self.t.send({"type": "control_request", "request_id": rid, "request": {"subtype": subtype}})
        async with asyncio.timeout(timeout):
            while True:
                msg = await self.t.recv()
                if msg is None:
                    tail = self.t.stderr_tail()
                    raise ProviderError("Claude Code stopped while starting" + (f": {tail}" if tail else ""))
                resp = msg.get("response") if msg.get("type") == "control_response" else None
                if isinstance(resp, dict) and resp.get("request_id") == rid:
                    if resp.get("subtype") != "success":
                        raise ProviderError(f"Claude Code refused {subtype}: {str(resp.get('error'))[:200]}")
                    return resp.get("response")

    async def prepare(self) -> None:
        """Signed in and locked down, proven by the CLI before the step: no
        model call, nothing about the screen sent."""
        try:
            await self.control("initialize")
            usage = await self.control("get_context_usage")
            mcp = await self.control("mcp_status")
        except TimeoutError as exc:
            raise ProviderError("Claude Code did not answer while starting") from exc
        check_prepared(usage, mcp)

    @property
    def alive(self) -> bool:
        return getattr(self.t, "alive", True)

    async def close(self) -> None:
        await self.t.close()


# A process waiting for the next step, per command line and event loop.
_STANDBY: dict[tuple[str, ...], tuple[asyncio.AbstractEventLoop, asyncio.Task]] = {}
_KEPT: dict[tuple[str, ...], ClaudeProcess] = {}


async def _spawn(argv: list[str], cwd: str | None, env: dict[str, str] | None, factory: Any) -> ClaudeProcess:
    transport = factory(argv, cwd) if factory else ProcessTransport(argv, cwd, env, label="Claude Code")
    if hasattr(transport, "start"):
        await transport.start()
    proc = ClaudeProcess(transport)
    try:
        await proc.prepare()
    except BaseException:
        await proc.close()
        raise
    return proc


def _start_standby(argv: list[str], cwd: str | None, env: dict[str, str] | None, factory: Any) -> None:
    key = tuple(argv)
    loop = asyncio.get_running_loop()
    held = _STANDBY.get(key)
    if held and held[0] is loop and not held[1].done():
        return
    task = loop.create_task(_spawn(argv, cwd, env, factory))
    task.add_done_callback(lambda t: t.cancelled() or t.exception())  # read when taken
    _STANDBY[key] = (loop, task)


async def _take(argv: list[str], cwd: str | None, env: dict[str, str] | None, factory: Any) -> ClaudeProcess:
    key = tuple(argv)
    loop = asyncio.get_running_loop()
    held = _STANDBY.pop(key, None)
    proc: ClaudeProcess | None = None
    if held and held[0] is loop:
        proc = await held[1]  # a CLI that failed its checks says why
        if proc is not None and not proc.alive:
            await proc.close()
            proc = None
    return proc or await _spawn(argv, cwd, env, factory)


async def close_all() -> None:
    for key, (loop, task) in list(_STANDBY.items()):
        _STANDBY.pop(key, None)
        if loop is asyncio.get_running_loop():
            try:
                proc = await task
                await proc.close()
            except (ProviderError, asyncio.CancelledError):
                pass
        else:
            task.cancel()
    for key, proc in list(_KEPT.items()):
        _KEPT.pop(key, None)
        await proc.close()


class ClaudeCodeProvider:
    """Plans through the user's own Claude Code CLI."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        *,
        claude_bin: str | None = None,
        workdir: str | None = None,
        effort: str = "low",
        argv: list[str] | None = None,
        transport_factory: Any = None,
        turn_timeout_s: float = 90.0,
        reuse_turns: int = 1,
        status_argv: list[str] | None = None,
    ):
        self.model = "" if model in ("", "default") else plan_cli.checked_model(model, "Claude Code")
        self.name = f"claude-code:{self.model or 'default'}"
        self.claude_bin = claude_bin
        self.workdir = workdir
        self.effort = effort
        self._argv = argv
        self._env: dict[str, str] | None = None
        self._factory = transport_factory
        self.turn_timeout_s = turn_timeout_s
        self.reuse_turns = max(1, reuse_turns)
        self.timing = StreamTiming()
        self.reported_model: str | None = None  # the model the CLI said it ran, last step
        self._status_argv = status_argv
        self._signed_in = False

    async def _ensure_signed_in(self) -> None:
        """Once per provider, before the first CLI starts: signed in, or a clear error."""
        if self._signed_in or self._status_argv is None:
            return
        issue = await asyncio.to_thread(signed_in_issue, self._status_argv)
        if issue:
            raise ProviderError(issue)
        self._signed_in = True

    def _launch(self) -> list[str]:
        if self._argv is None:
            if not self.claude_bin:
                raise CLAUDE.missing()
            self._env = CLAUDE.env(self.claude_bin)
            if self._status_argv is None:
                self._status_argv = [self.claude_bin, "auth", "status"]
            self._argv = launch_argv(self.claude_bin, self.model, self.effort)
        return self._argv

    def _cwd(self) -> str | None:
        if self.workdir:
            Path(self.workdir).mkdir(mode=0o700, parents=True, exist_ok=True)
        return self.workdir

    async def warm(self) -> None:
        """Start a CLI now and leave it waiting (nothing about the screen sent)."""
        argv = await asyncio.to_thread(self._launch) if self._argv is None else self._argv
        try:
            await self._ensure_signed_in()
        except ProviderError:
            return  # the step itself says why
        _start_standby(argv, self._cwd(), self._env, self._factory)

    async def _process(self) -> ClaudeProcess:
        argv = await asyncio.to_thread(self._launch) if self._argv is None else self._argv
        await self._ensure_signed_in()
        kept = _KEPT.pop(tuple(argv), None)
        if kept is not None and kept.alive:
            return kept
        proc = await _take(argv, self._cwd(), self._env, self._factory)
        # The next step's process starts now, while this one plans.
        _start_standby(argv, self._cwd(), self._env, self._factory)
        return proc

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        proc = await self._process()
        keep = False
        offset = 0
        streamed = False
        try:
            await proc.t.send(user_message(messages, images))
            self.timing.mark_headers()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.turn_timeout_s
            while True:
                if deadline - loop.time() <= 0:
                    raise TimeoutError
                async with asyncio.timeout_at(deadline):
                    msg = await proc.t.recv()
                if msg is None:
                    tail = proc.t.stderr_tail()
                    raise ProviderError("Claude Code stopped mid-step" + (f": {tail}" if tail else ""))
                kind = msg.get("type")
                if kind == "system" and msg.get("subtype") == "init" and msg.get("model"):
                    proc.model = str(msg["model"])  # what the CLI reports it runs, for usage logs
                if not proc.checked:
                    if kind == "system" and msg.get("subtype") != "init":
                        continue
                    check_init(msg)
                    proc.checked = True
                    continue
                if kind == "stream_event":
                    ev = msg.get("event") or {}
                    if (
                        ev.get("type") == "content_block_start"
                        and (ev.get("content_block") or {}).get("type") in TOOL_BLOCKS
                    ):
                        raise ProviderError(
                            "Claude Code started a tool, which Freefall does not allow; the step was stopped"
                        )
                    delta = ev.get("delta") or {}
                    if ev.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                        text = str(delta.get("text") or "")
                        if text:
                            streamed = True
                            self.timing.mark_token()
                            yield Delta(text, offset)
                            offset += len(text)
                elif kind == "assistant":
                    body = msg.get("message") or {}
                    blocks = body.get("content") or []
                    if any(isinstance(b, dict) and b.get("type") in TOOL_BLOCKS for b in blocks):
                        raise ProviderError(
                            "Claude Code started a tool, which Freefall does not allow; the step was stopped"
                        )
                    text = "".join(
                        str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
                    )
                    if msg.get("error"):
                        raise ProviderError(error_words(text or str(msg["error"]), str(msg["error"])))
                    if text and not streamed:  # a CLI without partial messages: the whole text at once
                        self.timing.mark_token()
                        yield Delta(text, offset)
                        offset += len(text)
                elif kind == "result":
                    usage = msg.get("usage") or {}
                    self.timing.input_tokens = usage.get("input_tokens", self.timing.input_tokens)
                    self.timing.output_tokens = usage.get("output_tokens", self.timing.output_tokens)
                    self.timing.cache_read_tokens = usage.get("cache_read_input_tokens")
                    self.timing.cache_creation_tokens = usage.get("cache_creation_input_tokens")
                    self.timing.duration_ms = msg.get("duration_ms")
                    self.timing.duration_api_ms = msg.get("duration_api_ms")
                    if msg.get("is_error"):
                        raise ProviderError(error_words(str(msg.get("result") or msg.get("subtype") or "failed")))
                    proc.turns += 1
                    keep = proc.turns < self.reuse_turns
                    break
        except TimeoutError as exc:
            raise ProviderError(f"the Claude Code step took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            if keep and self._argv is not None:
                _KEPT[tuple(self._argv)] = proc
            else:
                # Stopped, failed or done: this process served its step.
                try:
                    task = asyncio.ensure_future(proc.close())
                    task.add_done_callback(lambda t: t.cancelled() or t.exception())
                except RuntimeError:
                    pass
            self.timing.mark_done()
            self.reported_model = proc.model


def create(model: str, config: Any) -> ClaudeCodeProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return ClaudeCodeProvider(
        model,
        claude_bin=CLAUDE.find(config),
        workdir=str(data_dir / "claude-code-workdir"),
        effort=getattr(config, "claude_code_effort", "low"),
    )
