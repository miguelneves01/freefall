"""Gemini CLI provider: plans with the user's Google account through Gemini CLI.

`gemini-cli:` (or `gemini-cli:<model>`) runs the Gemini CLI the user already
installed and signed in with (`gemini`, then Sign in with Google: the free
tier, Google AI Pro or Ultra, or a Code Assist licence), in its Agent Client
Protocol mode (`gemini --acp`, JSON-RPC over stdio). People with a Google
account can then plan without a Gemini API key.

The process stays alive: Gemini CLI takes seconds to start, so starting one
per step would cost more than the model does. Each step is a fresh ACP
session (`session/new`, one `session/prompt`, then `session/close`), so no
history from one step leaks into the next; the brain sends the full context
every step, as for any provider. Text is passed on as it streams, so the
first command line runs while the model is still writing the rest.

Locked down, fail closed:

- The client advertises no file system and no terminal, and `session/new`
  gets no MCP servers. The CLI starts with a policy that denies every tool
  (`toolName = "*"`, decision deny), no extensions (`-e none`), only an MCP
  server name that does not exist (`--allowed-mcp-server-names`), and, when
  the machine has no system settings of its own, system settings that turn
  hooks off.
- Any tool call the agent reports, any permission request (answered
  "cancelled") and any other agent request (fs/*, terminal/*: "method not
  found") stops the step and cancels the session.
- The environment is trimmed (plan_cli.child_env): no GEMINI_API_KEY or
  GOOGLE_API_KEY, so the CLI uses the account it is signed in to. Freefall
  never reads the CLI's credentials and never calls `authenticate`.

Frames go inline as ACP image blocks, never to disk.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from .. import __version__
from . import plan_cli
from .base import Delta, Frame, Message, ProviderError, StreamTiming, ToolSpec
from .plan_cli import CLISpec, ProcessTransport, Transport

GEMINI = CLISpec(
    tool="Gemini",
    binary="gemini",
    plan="your Google account",
    bin_setting="gemini_cli_bin",
    bin_env="FREEFALL_GEMINI_BIN",
    sign_in="Run `gemini` in a terminal once and choose Sign in with Google.",
    install="Install it yourself (npm install -g @google/gemini-cli, see geminicli.com).",
    keep_env=frozenset({"GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GEMINI_CLI_HOME"}),
)

PREAMBLE = (
    "You are the planner inside Freefall, running through Gemini CLI with every tool turned off. "
    "Do not call any tool. Answer only with the command lines your instructions describe, one per line.\n\n"
)
DENY_ALL_POLICY = '[[rule]]\ntoolName = "*"\ndecision = "deny"\npriority = 999\n'
NO_HOOKS_SETTINGS = {"hooksConfig": {"enabled": False}, "mcpServers": {}}
NO_SUCH_MCP_SERVER = "freefall-none"
PROTOCOL_VERSION = 1
AUTH_ERROR = -32000
IGNORED_UPDATES = {
    "agent_thought_chunk",
    "plan",
    "available_commands_update",
    "current_mode_update",
    "usage_update",
    "session_info_update",
    "user_message_chunk",
}


def system_settings_path() -> Path:
    """Where Gemini CLI reads machine-wide settings when nothing overrides it."""
    if sys.platform == "darwin":
        return Path("/Library/Application Support/GeminiCli/settings.json")
    if os.name == "nt":
        return Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "gemini-cli" / "settings.json"
    return Path("/etc/gemini-cli/settings.json")


def write_lockdown(workdir: Path) -> tuple[Path, Path | None]:
    """The deny-all policy file, and the no-hooks system settings when this
    machine has none of its own (an admin's settings are never replaced)."""
    workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    policy = workdir / "freefall-deny-all.toml"
    policy.write_text(DENY_ALL_POLICY, encoding="utf-8")
    settings = None
    if not system_settings_path().exists():
        settings = workdir / "freefall-system-settings.json"
        settings.write_text(json.dumps(NO_HOOKS_SETTINGS), encoding="utf-8")
    return policy, settings


def launch_argv(gemini: str, model: str, policy: Path) -> list[str]:
    argv = [
        gemini,
        "--acp",
        "--policy",
        str(policy),
        "--extensions",
        "none",
        "--allowed-mcp-server-names",
        NO_SUCH_MCP_SERVER,
    ]
    if model:
        argv += ["--model", plan_cli.checked_model(model, "Gemini CLI")]
    return argv


def auth_words(err: Any) -> str:
    """Gemini CLI's error in plain words, with the sign-in step when it is about the account."""
    code = err.get("code") if isinstance(err, dict) else None
    msg = str((err.get("message") if isinstance(err, dict) else None) or "unknown error")[:300]
    low = msg.lower()
    if code == AUTH_ERROR or "auth" in low or "api key" in low or "login" in low or "credential" in low:
        return f"Gemini CLI is not signed in ({msg}). {GEMINI.sign_in}"
    return f"Gemini CLI error: {msg}"


# ------------------------------------------------------------------ ACP client
class AcpClient:
    """JSON-RPC over the CLI's stdio. Routes session updates and agent
    requests to the session they belong to; refuses everything else."""

    def __init__(self, transport: Transport):
        self.t = transport
        self._next = 0
        self._pending: dict[Any, asyncio.Future] = {}
        self._sessions: dict[str, asyncio.Queue] = {}
        self._reader: asyncio.Task | None = None
        self.closed = False
        self.capabilities: dict = {}
        self.loop = asyncio.get_running_loop()

    async def start(self) -> None:
        self._reader = asyncio.create_task(self._read_loop())
        init = await self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
                "clientInfo": {"name": "freefall", "title": "Freefall", "version": __version__},
            },
            timeout=60,
        )
        init = init if isinstance(init, dict) else {}
        if init.get("protocolVersion") != PROTOCOL_VERSION:
            raise ProviderError(f"Gemini CLI speaks ACP version {init.get('protocolVersion')!r}; Freefall needs 1")
        self.capabilities = init.get("agentCapabilities") or {}
        if not (self.capabilities.get("promptCapabilities") or {}).get("image"):
            raise ProviderError("this Gemini CLI does not take images over ACP; update it (`gemini --version`)")

    async def _read_loop(self) -> None:
        try:
            while (msg := await self.t.recv()) is not None:
                if "method" in msg:
                    raw = msg.get("params")
                    params: dict = raw if isinstance(raw, dict) else {}
                    q = self._sessions.get(str(params.get("sessionId") or ""))
                    if q is not None:
                        q.put_nowait(msg)
                    elif "id" in msg:
                        await self.reply(msg, error={"code": -32601, "message": "not supported by Freefall"})
                elif "id" in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        fut.set_result(msg)
        except ProviderError:
            pass
        finally:
            self.closed = True
            tail = self.t.stderr_tail()
            gone = ProviderError("Gemini CLI stopped" + (f": {tail}" if tail else ""))
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(gone)
            self._pending.clear()
            for q in self._sessions.values():
                q.put_nowait(None)

    async def send_request(self, method: str, params: dict) -> asyncio.Future:
        """Send a request; the returned future holds the raw reply."""
        if self.closed:
            raise ProviderError("Gemini CLI is not running")
        self._next += 1
        rid = self._next
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        try:
            await self.t.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        except ProviderError:
            self._pending.pop(rid, None)
            raise
        return fut

    async def request(self, method: str, params: dict, timeout: float = 60) -> Any:
        fut = await self.send_request(method, params)
        try:
            async with asyncio.timeout(timeout):
                msg = await fut
        except TimeoutError as exc:
            raise ProviderError(f"Gemini CLI did not answer {method} in {timeout:.0f} s") from exc
        if "error" in msg:
            raise ProviderError(auth_words(msg["error"]))
        return msg.get("result")

    async def notify(self, method: str, params: dict) -> None:
        try:
            await self.t.send({"jsonrpc": "2.0", "method": method, "params": params})
        except ProviderError:
            pass

    async def reply(self, request: dict, result: Any = None, error: dict | None = None) -> None:
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": request["id"]}
        body.update({"error": error} if error is not None else {"result": result})
        try:
            await self.t.send(body)
        except ProviderError:
            pass

    def subscribe(self, session_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._sessions[session_id] = q
        if self.closed:
            q.put_nowait(None)
        return q

    def unsubscribe(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def close(self) -> None:
        self.closed = True
        await self.t.close()
        if self._reader:
            self._reader.cancel()


_CLIENTS: dict[tuple[str, ...], AcpClient] = {}
_LOCKS: dict[tuple[str, ...], tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}


async def shared_client(argv: list[str], cwd: str | None, env: dict[str, str] | None, factory: Any = None) -> AcpClient:
    """One Gemini CLI process per command line and event loop, started once."""
    loop = asyncio.get_running_loop()
    key = tuple(argv)
    if key not in _LOCKS or _LOCKS[key][0] is not loop:
        _LOCKS[key] = (loop, asyncio.Lock())
    async with _LOCKS[key][1]:
        client = _CLIENTS.get(key)
        if client is not None and not client.closed and client.loop is loop:
            return client
        transport = factory(argv, cwd) if factory else ProcessTransport(argv, cwd, env, label="Gemini CLI")
        if hasattr(transport, "start"):
            await transport.start()
        client = AcpClient(transport)
        try:
            await client.start()
        except BaseException:
            await client.close()
            raise
        _CLIENTS[key] = client
        return client


async def close_all() -> None:
    for key, client in list(_CLIENTS.items()):
        _CLIENTS.pop(key, None)
        await client.close()
    _LOCKS.clear()


def build_prompt(messages: Sequence[Message], images: Sequence[Frame]) -> list[dict]:
    """ACP v1 has no system prompt: the preamble and the brain's system prompt lead the text block."""
    system, text = plan_cli.prompt_text(messages, PREAMBLE)
    blocks: list[dict] = []
    for f in images:
        mime, data = plan_cli.frame_media(f)
        blocks.append({"type": "image", "mimeType": mime, "data": data})
    blocks.append({"type": "text", "text": f"{system}\n\n---\n\n{text}"})
    return blocks


class GeminiCLIProvider:
    """Plans with the user's Google account through their own Gemini CLI."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        *,
        gemini_bin: str | None = None,
        workdir: str | None = None,
        argv: list[str] | None = None,
        transport_factory: Any = None,
        turn_timeout_s: float = 90.0,
    ):
        self.model = "" if model in ("", "default") else plan_cli.checked_model(model, "Gemini CLI")
        self.name = f"gemini-cli:{self.model or 'default'}"
        self.gemini_bin = gemini_bin
        self.workdir = workdir
        self._argv = argv
        self._env: dict[str, str] | None = None
        self._factory = transport_factory
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    def _launch(self) -> list[str]:
        if self._argv is None:
            if not self.gemini_bin:
                raise GEMINI.missing()
            work = Path(self.workdir or Path.home() / ".freefall" / "gemini-cli-workdir")
            policy, settings = write_lockdown(work)
            env = GEMINI.env(self.gemini_bin)
            if settings is not None:
                env["GEMINI_CLI_SYSTEM_SETTINGS_PATH"] = str(settings)
            self._env = env
            self._argv = launch_argv(self.gemini_bin, self.model, policy)
        return self._argv

    async def _client(self) -> AcpClient:
        argv = await asyncio.to_thread(self._launch) if self._argv is None else self._argv
        if self.workdir:
            Path(self.workdir).mkdir(mode=0o700, parents=True, exist_ok=True)
        return await shared_client(argv, self.workdir, self._env, self._factory)

    async def warm(self) -> None:
        """Start the CLI now (no session, nothing about the screen sent)."""
        await self._client()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        client = await self._client()
        cwd = str(Path(self.workdir).resolve()) if self.workdir else str(Path.home())
        new = await client.request("session/new", {"cwd": cwd, "mcpServers": []})
        sid = str((new or {}).get("sessionId") or "")
        if not sid:
            raise ProviderError("Gemini CLI session/new returned no session id")
        queue = client.subscribe(sid)
        finished = False
        offset = 0
        prompt: asyncio.Future | None = None
        try:
            prompt = await client.send_request(
                "session/prompt", {"sessionId": sid, "prompt": build_prompt(messages, images)}
            )
            self.timing.mark_headers()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.turn_timeout_s
            getter: asyncio.Task | None = None
            while True:
                if deadline - loop.time() <= 0:
                    raise TimeoutError
                getter = getter or asyncio.ensure_future(queue.get())
                async with asyncio.timeout_at(deadline):
                    done, _ = await asyncio.wait({getter, prompt}, return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    msg = getter.result()
                    getter = None
                    if msg is None:
                        raise ProviderError("Gemini CLI stopped mid-step")
                    text = await self._handle(client, msg)
                    if text:
                        self.timing.mark_token()
                        yield Delta(text, offset)
                        offset += len(text)
                    continue
                if getter is not None:
                    getter.cancel()
                    # Updates already queued belong to this step: pass them on.
                    while not queue.empty():
                        msg = queue.get_nowait()
                        if msg is None:
                            break
                        text = await self._handle(client, msg)
                        if text:
                            self.timing.mark_token()
                            yield Delta(text, offset)
                            offset += len(text)
                reply = prompt.result()
                finished = True
                if "error" in reply:
                    raise ProviderError(auth_words(reply["error"]))
                stop = (reply.get("result") or {}).get("stopReason")
                if stop not in ("end_turn", "max_tokens", None):
                    raise ProviderError(f"Gemini CLI stopped the step ({stop})")
                break
        except TimeoutError as exc:
            raise ProviderError(f"the Gemini CLI step took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            client.unsubscribe(sid)
            if not client.closed:
                if not finished:
                    await client.notify("session/cancel", {"sessionId": sid})
                if "close" in (client.capabilities.get("sessionCapabilities") or {}):
                    # Fire and forget, so a stop is never held up by the CLI.
                    try:
                        task = asyncio.ensure_future(client.request("session/close", {"sessionId": sid}, timeout=5))
                        task.add_done_callback(lambda t: t.cancelled() or t.exception())
                    except RuntimeError:
                        pass  # the event loop is already shutting down
            if prompt is not None and not prompt.done():
                prompt.cancel()
            self.timing.mark_done()

    @staticmethod
    async def _handle(client: AcpClient, msg: dict) -> str:
        """Text to pass on, or "" ; raises on anything Freefall does not allow."""
        method = msg.get("method")
        params = msg.get("params") or {}
        if "id" in msg:  # a request from the agent
            if method == "session/request_permission":
                await client.reply(msg, {"outcome": {"outcome": "cancelled"}})
            else:
                await client.reply(msg, error={"code": -32601, "message": "not supported by Freefall"})
            raise ProviderError(
                f"Gemini CLI asked for {method or 'a tool'}, which Freefall does not allow; the step was stopped"
            )
        if method != "session/update":
            return ""
        update = params.get("update") or {}
        kind = update.get("sessionUpdate")
        if kind == "agent_message_chunk":
            content = update.get("content") or {}
            return str(content.get("text") or "") if content.get("type") == "text" else ""
        if kind in ("tool_call", "tool_call_update"):
            raise ProviderError("Gemini CLI started a tool, which Freefall does not allow; the step was stopped")
        if kind in IGNORED_UPDATES:
            return ""
        return ""


def create(model: str, config: Any) -> GeminiCLIProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return GeminiCLIProvider(model, gemini_bin=GEMINI.find(config), workdir=str(data_dir / "gemini-cli-workdir"))
