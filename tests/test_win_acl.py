"""Windows ACL trust (`win_acl`): handmade self-relative descriptors, so the
fail-closed rules are checked on every platform."""

from __future__ import annotations

import struct

import pytest

from freefall.providers import plan_cli, win_acl
from freefall.providers.base import ProviderError

USER = "S-1-5-21-1111111111-2222222222-3333333333-1001"
OTHER = "S-1-5-21-1111111111-2222222222-3333333333-1002"
USERS = "S-1-5-32-545"
EVERYONE = "S-1-1-0"
AUTH_USERS = "S-1-5-11"

FULL = 0x001F01FF
READ_EXECUTE = 0x001200A9
MODIFY = 0x001301BF


def sid(text: str) -> bytes:
    parts = text.split("-")
    authority, subs = int(parts[2]), [int(x) for x in parts[3:]]
    return bytes([1, len(subs)]) + authority.to_bytes(6, "big") + struct.pack(f"<{len(subs)}I", *subs)


def ace(sid_text: str, mask: int, ace_type: int = 0, flags: int = 0) -> bytes:
    body = struct.pack("<I", mask) + sid(sid_text)
    return struct.pack("<BBH", ace_type, flags, 4 + len(body)) + body


def acl(*aces: bytes, count: int | None = None, size_delta: int = 0) -> bytes:
    body = b"".join(aces)
    return struct.pack("<BBHHH", 2, 0, 8 + len(body) + size_delta, len(aces) if count is None else count, 0) + body


def descriptor(
    owner: str | None = USER, dacl: bytes | None = None, present: bool = True, relative: bool = True
) -> bytes:
    control = (win_acl.SE_SELF_RELATIVE if relative else 0) | (win_acl.SE_DACL_PRESENT if present else 0)
    owner_bytes = sid(owner) if owner else b""
    off_owner = 20 if owner else 0
    off_dacl = 20 + len(owner_bytes) if dacl is not None else 0
    head = struct.pack("<BBHIIII", 1, 0, control, off_owner, 0, 0, off_dacl)
    return head + owner_bytes + (dacl or b"")


def normal_dacl(*extra: bytes) -> bytes:
    return acl(
        ace(win_acl.SYSTEM, FULL),
        ace(win_acl.ADMINISTRATORS, FULL),
        ace(USER, FULL),
        ace(USERS, READ_EXECUTE),
        *extra,
    )


def test_sid_round_trip():
    for text in (USER, win_acl.SYSTEM, win_acl.TRUSTED_INSTALLER, EVERYONE):
        parsed, size = win_acl.parse_sid(sid(text), 0)
        assert parsed == text and size == len(sid(text))


@pytest.mark.parametrize("owner", [USER, win_acl.SYSTEM, win_acl.ADMINISTRATORS, win_acl.TRUSTED_INSTALLER])
def test_a_normal_install_is_trusted(owner):
    assert win_acl.descriptor_issue(descriptor(owner, normal_dacl()), USER) is None


def test_a_deny_ace_never_makes_it_less_trusted():
    dacl = normal_dacl(ace(EVERYONE, FULL, ace_type=win_acl.ACCESS_DENIED_ACE_TYPE))
    assert win_acl.descriptor_issue(descriptor(USER, dacl), USER) is None


def test_an_inherit_only_ace_does_not_apply_to_the_object_itself():
    dacl = normal_dacl(ace(AUTH_USERS, MODIFY, flags=win_acl.INHERIT_ONLY_ACE))
    assert win_acl.descriptor_issue(descriptor(USER, dacl), USER) is None


def test_another_owner_is_refused():
    assert "owned by" in win_acl.descriptor_issue(descriptor(OTHER, normal_dacl()), USER)


def test_an_unknown_current_user_is_refused():
    assert win_acl.descriptor_issue(descriptor(USER, normal_dacl()), None) is not None


@pytest.mark.parametrize(
    "mask",
    [MODIFY, FULL, 0x2, 0x4, 0x40, 0x10000, 0x40000, 0x80000, 0x10000000, 0x40000000],
    ids=["modify", "full", "write", "append", "delete-child", "delete", "write-dac", "write-owner", "g-all", "g-write"],
)
@pytest.mark.parametrize("who", [USERS, EVERYONE, AUTH_USERS, OTHER])
def test_any_other_principal_that_can_change_it_is_refused(who, mask):
    issue = win_acl.descriptor_issue(descriptor(USER, normal_dacl(ace(who, mask))), USER)
    assert issue and who in issue


def test_no_dacl_or_a_null_dacl_is_refused():
    assert "no DACL" in win_acl.descriptor_issue(descriptor(USER, None, present=True), USER)
    assert "no DACL" in win_acl.descriptor_issue(descriptor(USER, normal_dacl(), present=False), USER)


def test_no_owner_is_refused():
    assert win_acl.descriptor_issue(descriptor(None, normal_dacl()), USER) == "no owner"


@pytest.mark.parametrize("ace_type", [0x05, 0x09, 0x0B, 0x04, 0x11, 0x02])
def test_object_callback_and_other_ace_types_are_refused(ace_type):
    dacl = normal_dacl(ace(EVERYONE, READ_EXECUTE, ace_type=ace_type))
    assert "unsupported ACE type" in win_acl.descriptor_issue(descriptor(USER, dacl), USER)


def test_an_ace_count_past_the_acl_is_refused():
    dacl = acl(ace(USER, FULL), count=2)
    assert "unreadable" in win_acl.descriptor_issue(descriptor(USER, dacl), USER)


def test_an_acl_size_past_the_descriptor_is_refused():
    dacl = acl(ace(USER, FULL), size_delta=64)
    assert "unreadable" in win_acl.descriptor_issue(descriptor(USER, dacl), USER)


def test_an_ace_past_the_acl_size_is_refused():
    # The second ACE's bytes are in the buffer but outside AclSize: a writable
    # grant hidden past the ACL must not be skipped as if it were not there.
    dacl = acl(ace(USER, FULL), ace(EVERYONE, MODIFY), size_delta=-8)
    assert "unreadable" in win_acl.descriptor_issue(descriptor(USER, dacl), USER)


def test_a_truncated_sid_in_an_ace_is_refused():
    bad = bytearray(ace(EVERYONE, MODIFY))
    bad[9] = 5  # claims five sub-authorities in a SID that has one
    dacl = acl(ace(USER, FULL), bytes(bad))
    assert "unreadable" in win_acl.descriptor_issue(descriptor(USER, dacl), USER)


def test_garbage_and_absolute_descriptors_are_refused():
    assert "unreadable" in win_acl.descriptor_issue(b"\x01\x00", USER)
    assert "unreadable" in win_acl.descriptor_issue(descriptor(USER, normal_dacl(), relative=False), USER)


def test_off_windows_no_path_is_trusted_by_acl():
    assert win_acl.path_issue(".") == "not Windows"
    assert win_acl.available() is False


# ------------------------------------------------------------------ plan_cli wiring
def test_windows_trust_uses_the_acl_check(monkeypatch, tmp_path):
    monkeypatch.setattr(plan_cli.os, "name", "nt")
    monkeypatch.setattr(win_acl, "available", lambda: True)
    seen = []
    monkeypatch.setattr(win_acl, "path_issue", lambda p: seen.append(p) or None)
    assert plan_cli.ownership_issue("Gemini") is None
    assert plan_cli._safe_owner(tmp_path) is True
    monkeypatch.setattr(win_acl, "path_issue", lambda p: "Users may change it")
    assert plan_cli._safe_owner(tmp_path) is False
    assert seen == [tmp_path]


def test_windows_without_a_known_user_finds_no_cli(monkeypatch):
    monkeypatch.setattr(plan_cli.os, "name", "nt")
    monkeypatch.setattr(win_acl, "available", lambda: False)
    assert "could not be checked" in plan_cli.ownership_issue("Gemini")
    assert plan_cli.find_cli("gemini", tool="Gemini") is None


SHIM = '@ECHO off\r\n"%_prog%"  "%dp0%\\node_modules\\@google\\gemini-cli\\bundle\\gemini.js" %*\r\n'


def test_an_npm_shim_whose_script_others_can_change_is_refused(tmp_path, monkeypatch):
    npm = tmp_path / "npm"
    npm.mkdir()
    shim = npm / "gemini.cmd"
    shim.write_text(SHIM, encoding="utf-8")
    script = npm / "node_modules" / "@google" / "gemini-cli" / "bundle" / "gemini.js"
    script.parent.mkdir(parents=True)
    script.write_text("// cli", encoding="utf-8")
    unsafe = script.parent.parent  # .../@google/gemini-cli
    monkeypatch.setattr(plan_cli, "_safe_owner", lambda p: p.resolve() != unsafe.resolve())
    with pytest.raises(ProviderError, match="other users could change"):
        plan_cli.launch_prefix(str(shim))
