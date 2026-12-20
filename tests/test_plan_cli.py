"""plan_cli: what the signed-in CLI providers share (finding, launching, env)."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from freefall.providers import ProviderError, plan_cli

SHIM = (
    "@ECHO off\r\nGOTO start\r\n:find_dp0\r\nSET dp0=%~dp0\r\nEXIT /b\r\n:start\r\nSETLOCAL\r\nCALL :find_dp0\r\n"
    'IF EXIST "%dp0%\\node.exe" (\r\n  SET "_prog=%dp0%\\node.exe"\r\n) ELSE (\r\n  SET "_prog=node"\r\n'
    "  SET PATHEXT=%PATHEXT:;.JS;=;%\r\n)\r\n\r\nendLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & "
    '"%_prog%"  "%dp0%\\node_modules\\@google\\gemini-cli\\bundle\\gemini.js" %*\r\n'
)


def _exe(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_windows_looks_for_the_exe_then_the_npm_shim_only():
    assert plan_cli.exe_names("gemini", windows=True) == ["gemini.exe", "gemini.cmd"]
    assert plan_cli.exe_names("gemini", windows=False) == ["gemini"]


posix_trust = pytest.mark.skipif(sys.platform == "win32", reason="POSIX ownership checks (Windows: #633)")


@posix_trust
def test_an_npm_shim_runs_as_node_and_its_script_never_through_cmd(tmp_path):
    npm = tmp_path / "npm"
    shim = _exe(npm / "gemini.cmd", SHIM)
    node = _exe(npm / "node.exe")
    script = npm / "node_modules" / "@google" / "gemini-cli" / "bundle" / "gemini.js"
    script.parent.mkdir(parents=True)
    script.write_text("// cli", encoding="utf-8")
    os.chmod(npm, 0o755)
    prefix = plan_cli.launch_prefix(str(shim))
    assert prefix == [str(node), str(script.resolve())]


@posix_trust
def test_a_shim_pointing_outside_its_folder_is_refused(tmp_path):
    npm = tmp_path / "npm"
    bad = SHIM.replace("node_modules\\@google\\gemini-cli\\bundle\\gemini.js", "..\\evil\\x.js")
    shim = _exe(npm / "gemini.cmd", bad)
    _exe(npm / "node.exe")
    _exe(tmp_path / "evil" / "x.js")
    with pytest.raises(ProviderError, match="outside its own folder"):
        plan_cli.launch_prefix(str(shim))


def test_a_cmd_that_is_not_an_npm_shim_is_refused(tmp_path):
    shim = _exe(tmp_path / "gemini.cmd", "@echo off\r\ncalc.exe %*\r\n")
    with pytest.raises(ProviderError, match="not an npm launcher"):
        plan_cli.launch_prefix(str(shim))


def test_anything_else_runs_as_itself():
    assert plan_cli.launch_prefix("/usr/local/bin/claude") == ["/usr/local/bin/claude"]
    assert plan_cli.launch_prefix(r"C:\Users\me\.local\bin\claude.exe") == [r"C:\Users\me\.local\bin\claude.exe"]


def test_model_names_are_one_plain_argument():
    assert plan_cli.checked_model("gemini-3.6-flash", "x") == "gemini-3.6-flash"
    assert plan_cli.checked_model("claude-opus-5-5[1m]", "x") == "claude-opus-5-5[1m]"
    for bad in ("a b", 'a"b', "a&b", "a|b", "%PATH%", "-flag"):
        with pytest.raises(ProviderError):
            plan_cli.checked_model(bad, "x")


def test_the_trimmed_environment_keeps_what_windows_needs_and_no_key(tmp_path):
    env = {"SystemRoot": r"C:\WINDOWS", "APPDATA": r"C:\Users\me\AppData\Roaming", "ANTHROPIC_API_KEY": "k", "PATH": ""}
    out = plan_cli.child_env("/x/claude", env, tmp_path, windows=True)
    assert out["SystemRoot"] == r"C:\WINDOWS" and "APPDATA" in out and "ANTHROPIC_API_KEY" not in out


@posix_trust
def test_find_cli_takes_the_first_trusted_install_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(plan_cli, "_candidate_dirs", lambda h: [str(h / ".local/bin")])
    found = _exe(home / ".local/bin" / "gemini", "#!/bin/sh\n")
    for d in (home, home / ".local", home / ".local/bin"):
        os.chmod(d, 0o755)
    assert plan_cli.find_cli("gemini", env={"PATH": ""}, home=home, tool="Gemini") == str(found)
    assert plan_cli.find_cli("gemini", "relative/gemini", env={}, home=home) is None


def test_spec_hints_name_the_cli_and_the_setting():
    from freefall.providers.gemini_cli import GEMINI

    assert "gemini_cli_bin" in GEMINI.install_hint and "FREEFALL_GEMINI_BIN" in GEMINI.install_hint
    assert "Sign in with Google" in GEMINI.install_hint
