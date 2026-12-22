"""Shared ground for the providers that plan through a CLI the user signed in to.

`chatgpt:` (Codex CLI) and `gemini-cli:` (Gemini CLI) do the same few things,
and this module is where they live once:

- find the CLI the user installed, in the usual install folders and then the
  absolute PATH folders, and trust it only when nobody but root, admins or
  this user can replace it (`find_cli`, `trusted_executable`; on Windows by
  owner and DACL, `win_acl`). On Windows the
  `.exe` comes first, then an npm `.cmd` shim, which is never run through
  cmd.exe: it is resolved to `node.exe <script.js>` (`launch_prefix`), so no
  argument is ever parsed by a batch file. Prompts go over stdin, never argv.
- run it with a trimmed environment (no API keys of any vendor, so the CLI
  uses the plan it is signed in to) and the home or an empty folder as the
  working folder (`child_env`, `run_cli`);
- keep one process alive and talk to it over its stdio, one JSON object per
  line (`ProcessTransport`), so a turn does not pay for a process start;
- say what to do when the CLI is missing or signed out (`CLISpec.hints`).

Freefall never reads, copies or forwards a CLI's credentials: sign-in state
comes from the CLI's own status command or protocol, classified and never
printed.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import re
import subprocess
from collections import deque
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path
from typing import Any, Callable

from . import win_acl
from .base import ProviderError

# ------------------------------------------------------------------ trust
# Groups whose members can already act as root (macOS): a folder they may write
# to is as trusted as a root-owned one. Homebrew's /opt/homebrew/bin is admin-writable.
_TRUSTED_GIDS = {0, 80}  # wheel, admin
_SYSTEM_PATH = ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]


def _candidate_dirs(home: Path) -> list[str]:
    """Where a signed-in CLI usually lives. Searched before PATH, so an earlier
    PATH folder cannot shadow a normal install."""
    dirs = [
        str(home / ".local/bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
        str(home / ".npm-global/bin"),
        str(home / ".bun/bin"),
        str(home / ".volta/bin"),
        str(home / ".cargo/bin"),
    ]
    dirs += sorted(glob(str(home / ".nvm/versions/node/*/bin")), reverse=True)
    if os.name == "nt":
        appdata = os.environ.get("APPDATA") or str(home / "AppData/Roaming")
        dirs.append(str(Path(appdata) / "npm"))
    return dirs


def ownership_issue(tool: str = "Codex") -> str | None:
    """Why no CLI can be trusted on this platform, or None. POSIX checks owner
    and mode bits; Windows checks owner and DACL (`win_acl`) and needs the
    current user's SID for that."""
    if os.name == "nt":
        if win_acl.available():
            return None
        return (
            f"Freefall could not find a trusted {tool} CLI because Windows file permissions "
            "could not be checked (the current user is unknown). Choose another provider."
        )
    if not hasattr(os, "getuid"):
        return (
            f"Freefall could not find a trusted {tool} CLI because file ownership checks "
            "are unavailable on this platform. Choose another provider."
        )
    return None


def _safe_owner(path: Path) -> bool:
    """Owned by root or this user, not writable by others (or by a group that is not wheel/admin)."""
    if ownership_issue():
        return False
    if os.name == "nt":
        return win_acl.path_issue(path) is None
    try:
        st = path.stat()
    except OSError:
        return False
    if st.st_uid not in (0, os.getuid()) or st.st_mode & 0o002:
        return False
    return not (st.st_mode & 0o020) or st.st_gid in _TRUSTED_GIDS


def trusted_executable(path: str | Path) -> str | None:
    """`path` itself (absolute, unresolved) when it is an executable file that
    nobody but root, admins or this user can replace: the file, its folder,
    and the file and folder a symlink points to. Else None."""
    p = Path(path)
    if not p.is_absolute():
        return None
    try:
        real = p.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not real.is_file() or not os.access(real, os.X_OK):
        return None
    if all(_safe_owner(x) for x in {p.parent, real, real.parent}):
        return str(p)
    return None


def _path_dirs(env: dict[str, str] | Any) -> list[str]:
    """PATH folders that may be searched: absolute only, never empty, relative or the current folder."""
    try:
        cwd = os.path.realpath(os.getcwd())
    except OSError:
        cwd = None
    out = []
    for entry in env.get("PATH", "").split(os.pathsep):
        if not entry or not os.path.isabs(entry) or os.path.realpath(entry) == cwd:
            continue
        out.append(entry)
    return out


def exe_names(binary: str, windows: bool | None = None) -> list[str]:
    """File names to look for: `claude` on macOS and Linux; on Windows the
    native `claude.exe` first, then the npm shim `claude.cmd` (resolved by
    `launch_prefix`, never run by cmd.exe). No other PATHEXT entry: a .bat,
    .vbs or .js found on PATH is not a CLI we can run without a shell."""
    windows = os.name == "nt" if windows is None else windows
    return [f"{binary}.exe", f"{binary}.cmd"] if windows else [binary]


def find_cli(
    binary: str,
    explicit: str = "",
    env: dict[str, str] | Any = None,
    home: Path | None = None,
    tool: str = "Codex",
) -> str | None:
    """Absolute path to the user's `binary` CLI, or None. Looks only; never installs.

    An explicit path must be absolute and trusted, and nothing else is tried.
    Otherwise the usual install folders come first, then absolute PATH folders
    (empty, relative and current-folder entries are skipped). Every candidate
    must pass `trusted_executable`. Callers keep the returned path and use it
    for every command they run."""
    if ownership_issue(tool):
        return None
    env = os.environ if env is None else env
    explicit = (explicit or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [*_candidate_dirs(home or Path.home()), *_path_dirs(env)]:
        if folder in seen or not _safe_owner(Path(folder)):
            continue
        seen.add(folder)
        for name in exe_names(binary):
            found = trusted_executable(os.path.join(folder, name))
            if found:
                return found
    return None


# An npm shim ends with a line like
#   "%_prog%"  "%dp0%\node_modules\@google\gemini-cli\bundle\gemini.js" %*
_SHIM_SCRIPT = re.compile(r'"%~?dp0%?\\([^"%]+\.(?:c|m)?js)"', re.I)


def launch_prefix(exe: str) -> list[str]:
    """The argv prefix that runs `exe` without a shell.

    A `.cmd` npm shim is resolved to `[node.exe, <script>]`: running a batch
    file means cmd.exe parses every argument (`&`, `|`, `%` and quotes act),
    which no quoting makes safe. The script must sit inside the shim's own
    folder, and node.exe must be next to the shim or found trusted the usual
    way. Anything else runs as itself."""
    if not exe.lower().endswith(".cmd"):
        return [exe]
    shim = Path(exe)
    try:
        text = shim.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ProviderError(f"could not read the CLI launcher {shim.name} ({exc.strerror or exc})") from exc
    m = _SHIM_SCRIPT.search(text)
    if not m:
        raise ProviderError(
            f"{shim.name} is not an npm launcher Freefall can resolve; install the CLI's .exe or point the "
            "provider's *_bin setting at node.exe's script instead"
        )
    folder = shim.parent.resolve()
    script = (folder / m.group(1).replace("\\", os.sep)).resolve()
    if folder not in script.parents or not script.is_file():
        raise ProviderError(f"{shim.name} points outside its own folder; Freefall will not run it")
    # node.exe runs the script, so the script and every folder between it and
    # the shim must be as safe as an executable would be.
    chain = [script, *script.parents[: script.parents.index(folder)]]
    if not all(_safe_owner(x) for x in chain):
        raise ProviderError(f"{shim.name} runs a script that other users could change; Freefall will not run it")
    node = trusted_executable(shim.parent / "node.exe") or find_cli("node", tool="Node.js")
    if not node or not node.lower().endswith(".exe"):
        raise ProviderError(f"{shim.name} needs Node.js (node.exe), and Freefall found no trusted one")
    return [node, str(script)]


# Environment a CLI gets: what it needs to run and reach the network, never
# the brain's API keys (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY and
# friends) or anything else. Without a key the CLI uses the plan it signed in to.
_ENV_KEEP = {
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "LANG",
    "TERM",
    "CODEX_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "https_proxy",
    "http_proxy",
    "no_proxy",
    "all_proxy",
    "__CF_USER_TEXT_ENCODING",
}
# What a Windows process needs to start and find its profile.
_ENV_KEEP_WINDOWS = {
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "USERPROFILE",
    "USERNAME",
    "USERDOMAIN",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "TEMP",
    "TMP",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
}


def child_env(
    exe: str,
    env: dict[str, str] | Any = None,
    home: Path | None = None,
    keep: frozenset[str] | set[str] = frozenset(),
    windows: bool | None = None,
) -> dict[str, str]:
    """A trimmed environment for a CLI. PATH holds only trusted folders: where
    the CLI was found, where it really lives (an npm install runs
    `#!/usr/bin/env node`), the usual install folders and the system ones.
    `keep` adds a CLI's own settings variables (never a key)."""
    env = os.environ if env is None else env
    windows = os.name == "nt" if windows is None else windows
    names = _ENV_KEEP | set(keep)
    out = {
        k: v
        for k, v in env.items()
        if k in names or k.startswith("LC_") or (windows and k.upper() in _ENV_KEEP_WINDOWS)
    }
    folders = [
        os.path.dirname(exe),
        os.path.dirname(os.path.realpath(exe)),
        *_candidate_dirs(home or Path.home()),
        *_SYSTEM_PATH,
    ]
    path: list[str] = []
    for f in folders:
        if f not in path and os.path.isdir(f) and _safe_owner(Path(f)):
            path.append(f)
    out["PATH"] = os.pathsep.join(path)
    return out


def run_cli(
    argv: list[str], timeout: float = 15, keep: frozenset[str] = frozenset()
) -> subprocess.CompletedProcess | None:
    """Run a CLI command once: trimmed environment, home folder as the working
    folder (no project config from wherever the brain was started)."""
    try:
        return subprocess.run(
            [*launch_prefix(argv[0]), *argv[1:]],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            env=child_env(argv[0], keep=keep),
            cwd=str(Path.home()),
        )
    except (OSError, subprocess.SubprocessError, ProviderError):
        return None


# ------------------------------------------------------------------ the CLI
_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@\[\]-]{0,127}$")


def checked_model(model: str, tool: str) -> str:
    """A model name safe to pass as one argv entry (no spaces, quotes or
    shell characters, so it means the same on every OS)."""
    if model and not _MODEL.match(model):
        raise ProviderError(f"{tool} model name {model[:40]!r} has characters Freefall will not pass on")
    return model


@dataclass(frozen=True)
class CLISpec:
    """What differs between the signed-in CLIs Freefall can plan with."""

    tool: str  # "Gemini CLI"
    binary: str  # "gemini"
    plan: str  # "your Google account"
    bin_setting: str  # config attribute with an explicit path, "gemini_cli_bin"
    bin_env: str  # environment variable with an explicit path
    sign_in: str  # how to sign in, one sentence
    install: str  # where to get it, one sentence
    keep_env: frozenset[str] = field(default_factory=frozenset)  # the CLI's own settings variables

    def find(self, config: Any = None, env: dict[str, str] | Any = None, home: Path | None = None) -> str | None:
        env = os.environ if env is None else env
        explicit = getattr(config, self.bin_setting, "") or env.get(self.bin_env) or ""
        return find_cli(self.binary, explicit, env=env, home=home, tool=self.tool)

    @property
    def sign_in_hint(self) -> str:
        return self.sign_in

    @property
    def install_hint(self) -> str:
        return (
            f"Freefall could not find a trusted {self.tool} CLI. {self.install} Then {self.sign_in[0].lower()}"
            f"{self.sign_in[1:]} Or set {self.bin_setting} / {self.bin_env} to its absolute path."
        )

    def missing(self) -> ProviderError:
        return ProviderError(ownership_issue(self.tool) or self.install_hint)

    def env(self, exe: str) -> dict[str, str]:
        return child_env(exe, keep=self.keep_env)


# ---------------------------------------------------------------------- transport
class Transport:
    """One peer that speaks newline-delimited JSON objects."""

    async def send(self, msg: dict) -> None:
        raise NotImplementedError

    async def recv(self) -> dict | None:
        """Next message, or None when the peer is gone."""
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError

    def stderr_tail(self) -> str:
        return ""


_LIVE_PIDS: set[int] = set()


@atexit.register
def _kill_leftovers() -> None:
    for pid in list(_LIVE_PIDS):
        try:
            os.kill(pid, 15)
        except OSError:
            pass


class ProcessTransport(Transport):
    """Runs a CLI as a child process and speaks JSON lines on its stdio."""

    def __init__(
        self,
        argv: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        label: str = "the Codex CLI",
    ):
        self.argv, self.cwd, self.label = argv, cwd, label
        self.env = child_env(argv[0]) if env is None else env
        self.proc: asyncio.subprocess.Process | None = None
        self._err: deque[str] = deque(maxlen=20)
        self._err_task: asyncio.Task | None = None

    async def start(self) -> None:
        try:
            argv = [*launch_prefix(self.argv[0]), *self.argv[1:]]
            self.proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=self.cwd,
                env=self.env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=32 * 1024 * 1024,
            )
        except OSError as exc:
            raise ProviderError(f"could not start {self.label} ({exc.strerror or exc})") from exc
        _LIVE_PIDS.add(self.proc.pid)
        self._err_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self.proc and self.proc.stderr
        while line := await self.proc.stderr.readline():
            self._err.append(line.decode("utf-8", "replace").rstrip())

    def stderr_tail(self) -> str:
        return " | ".join(list(self._err)[-3:])[-400:]

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def send(self, msg: dict) -> None:
        if not self.proc or not self.proc.stdin or self.proc.stdin.is_closing():
            raise ProviderError(f"{self.label} is not running")
        self.proc.stdin.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())
        try:
            await self.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise ProviderError(f"{self.label} closed its input") from exc

    async def recv(self) -> dict | None:
        assert self.proc and self.proc.stdout
        while True:
            try:
                line = await self.proc.stdout.readline()
            except (ValueError, asyncio.LimitOverrunError):
                continue  # an oversized line: skip it rather than stall
            if not line:
                return None
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                return msg

    async def close(self) -> None:
        p = self.proc
        if p is None:
            return
        if p.returncode is None:
            try:
                if p.stdin and not p.stdin.is_closing():
                    p.stdin.close()
                async with asyncio.timeout(2):
                    await p.wait()
            except (TimeoutError, ProcessLookupError, OSError):
                try:
                    p.kill()
                    await p.wait()
                except ProcessLookupError:
                    pass
        _LIVE_PIDS.discard(p.pid)
        if self._err_task:
            self._err_task.cancel()


def prompt_text(
    messages: Any, preamble: str = "", empty: str = "Look at the screen and choose the next commands."
) -> tuple[str, str]:
    """(system, user text) for CLIs that take one system prompt and one user turn."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    return preamble + system, text or empty


def frame_media(frame: Any) -> tuple[str, str]:
    """(mime type, base64 data) of a frame, kept in memory (never written to disk)."""
    return frame.mime, frame.b64()


Factory = Callable[[list[str], "str | None"], Transport]
