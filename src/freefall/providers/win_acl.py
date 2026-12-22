"""Windows file trust by ACL: the Windows twin of the POSIX owner/mode check.

A path is trusted only when its owner is this user, SYSTEM, Administrators or
TrustedInstaller, and no ACE in its DACL lets anyone else change it (write,
append, delete, take ownership or rewrite the DACL). Everything else fails
closed: a missing or NULL DACL, an unknown current user, a descriptor that does
not parse, an ACE that runs past the ACL, or any ACE type other than a plain
allow or deny (object, callback and conditional ACEs are not interpreted).

The descriptor parser is pure Python over the self-relative bytes that
GetFileSecurityW returns, so it is tested on every platform with handmade
descriptors; only `security_descriptor` and `current_user_sid` touch Win32.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

SYSTEM = "S-1-5-18"
ADMINISTRATORS = "S-1-5-32-544"
TRUSTED_INSTALLER = "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"
_ALWAYS_TRUSTED = frozenset({SYSTEM, ADMINISTRATORS, TRUSTED_INSTALLER})

SE_DACL_PRESENT = 0x0004
SE_SELF_RELATIVE = 0x8000
ACCESS_ALLOWED_ACE_TYPE = 0x00
ACCESS_DENIED_ACE_TYPE = 0x01
INHERIT_ONLY_ACE = 0x08

# Rights that let a principal replace or redirect the file, or a folder's
# contents. File and folder bits share values (FILE_WRITE_DATA = FILE_ADD_FILE,
# FILE_APPEND_DATA = FILE_ADD_SUBDIRECTORY).
MUTATE_MASK = (
    0x00000002  # FILE_WRITE_DATA / FILE_ADD_FILE
    | 0x00000004  # FILE_APPEND_DATA / FILE_ADD_SUBDIRECTORY
    | 0x00000010  # FILE_WRITE_EA
    | 0x00000040  # FILE_DELETE_CHILD
    | 0x00000100  # FILE_WRITE_ATTRIBUTES
    | 0x00010000  # DELETE
    | 0x00040000  # WRITE_DAC
    | 0x00080000  # WRITE_OWNER
    | 0x10000000  # GENERIC_ALL
    | 0x40000000  # GENERIC_WRITE
    | 0x02000000  # MAXIMUM_ALLOWED
)

_OWNER_SECURITY_INFORMATION = 0x1
_DACL_SECURITY_INFORMATION = 0x4


class DescriptorError(ValueError):
    """The bytes are not a security descriptor we can fully account for."""


def parse_sid(buf: bytes, offset: int, limit: int | None = None) -> tuple[str, int]:
    """(`S-1-...` string, byte length) of the SID at `offset`, never reading past `limit`."""
    limit = len(buf) if limit is None else min(limit, len(buf))
    if offset < 0 or offset + 8 > limit:
        raise DescriptorError("SID header out of bounds")
    revision, count = buf[offset], buf[offset + 1]
    if revision != 1 or count > 15:
        raise DescriptorError("unsupported SID")
    size = 8 + 4 * count
    if offset + size > limit:
        raise DescriptorError("SID out of bounds")
    authority = int.from_bytes(buf[offset + 2 : offset + 8], "big")
    subs = struct.unpack_from(f"<{count}I", buf, offset + 8)
    return "-".join(["S", "1", str(authority), *map(str, subs)]), size


def descriptor_issue(sd: bytes, user_sid: str | None) -> str | None:
    """Why the self-relative descriptor `sd` does not make its object
    trusted for `user_sid`, or None when it does."""
    if not user_sid:
        return "the current user's SID is unknown"
    trusted = _ALWAYS_TRUSTED | {user_sid}
    try:
        if len(sd) < 20:
            raise DescriptorError("descriptor too short")
        revision, _sbz, control, off_owner, _off_group, _off_sacl, off_dacl = struct.unpack_from("<BBHIIII", sd, 0)
        if revision != 1 or not control & SE_SELF_RELATIVE:
            raise DescriptorError("not a self-relative descriptor")
        if not off_owner:
            return "no owner"
        owner, _ = parse_sid(sd, off_owner)
        if owner not in trusted:
            return f"owned by {owner}"
        if not control & SE_DACL_PRESENT or not off_dacl:
            return "no DACL (everyone has full access)"
        if off_dacl + 8 > len(sd):
            raise DescriptorError("ACL header out of bounds")
        acl_rev, _s1, acl_size, ace_count, _s2 = struct.unpack_from("<BBHHH", sd, off_dacl)
        if acl_rev not in (2, 4) or acl_size < 8 or off_dacl + acl_size > len(sd):
            raise DescriptorError("ACL out of bounds")
        end = off_dacl + acl_size
        pos = off_dacl + 8
        for _ in range(ace_count):
            if pos + 4 > end:
                raise DescriptorError("ACE header past the ACL")
            ace_type, ace_flags, ace_size = struct.unpack_from("<BBH", sd, pos)
            if ace_size < 8 or ace_size % 4 or pos + ace_size > end:
                raise DescriptorError("ACE past the ACL")
            if ace_type == ACCESS_DENIED_ACE_TYPE:
                pass  # a deny only removes rights; ignoring it is the cautious reading
            elif ace_type != ACCESS_ALLOWED_ACE_TYPE:
                return f"unsupported ACE type 0x{ace_type:02x}"
            elif not ace_flags & INHERIT_ONLY_ACE:
                if ace_size < 16:
                    raise DescriptorError("allow ACE too short for a SID")
                (mask,) = struct.unpack_from("<I", sd, pos + 4)
                sid, _ = parse_sid(sd, pos + 8, pos + ace_size)
                if mask & MUTATE_MASK and sid not in trusted:
                    return f"{sid} may change it (access 0x{mask:08x})"
            pos += ace_size
    except (DescriptorError, struct.error) as exc:
        return f"unreadable security descriptor ({exc})"
    return None


# ------------------------------------------------------------------ Win32
def security_descriptor(path: str | Path) -> bytes | None:  # pragma: no cover - Windows only
    """Owner + DACL of `path` as self-relative bytes, or None when unreadable."""
    import ctypes
    from ctypes import wintypes

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    fn = advapi.GetFileSecurityW
    fn.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    fn.restype = wintypes.BOOL
    info = _OWNER_SECURITY_INFORMATION | _DACL_SECURITY_INFORMATION
    needed = wintypes.DWORD(0)
    fn(str(path), info, None, 0, ctypes.byref(needed))
    if not needed.value or needed.value > 1 << 20:
        return None
    buf = ctypes.create_string_buffer(needed.value)
    if not fn(str(path), info, buf, needed.value, ctypes.byref(needed)):
        return None
    return buf.raw[: needed.value]


_user_sid_cache: list[str | None] = []


def current_user_sid() -> str | None:  # pragma: no cover - Windows only
    """This process token's user SID (`S-1-5-21-...`), or None."""
    if _user_sid_cache:
        return _user_sid_cache[0]
    sid = None
    try:
        import ctypes
        from ctypes import wintypes

        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
        advapi.GetTokenInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        advapi.GetLengthSid.argtypes = [ctypes.c_void_p]
        advapi.GetLengthSid.restype = wintypes.DWORD
        advapi.IsValidSid.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        token = wintypes.HANDLE()
        if advapi.OpenProcessToken(kernel.GetCurrentProcess(), 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
            try:
                needed = wintypes.DWORD(0)
                advapi.GetTokenInformation(token, 1, None, 0, ctypes.byref(needed))  # TokenUser
                if 0 < needed.value <= 4096:
                    buf = ctypes.create_string_buffer(needed.value)
                    if advapi.GetTokenInformation(token, 1, buf, needed.value, ctypes.byref(needed)):
                        psid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
                        if psid and advapi.IsValidSid(psid):
                            raw = ctypes.string_at(psid, advapi.GetLengthSid(psid))
                            sid, _ = parse_sid(raw, 0)
            finally:
                kernel.CloseHandle(token)
    except (OSError, AttributeError, DescriptorError):
        sid = None
    _user_sid_cache.append(sid)
    return sid


def available() -> bool:
    """Whether this platform can run the ACL check (Windows with a known user)."""
    return os.name == "nt" and current_user_sid() is not None


def path_issue(path: str | Path) -> str | None:
    """Why `path` is not trusted on Windows, or None when it is."""
    if os.name != "nt":
        return "not Windows"
    sd = security_descriptor(path)
    if sd is None:
        return "its security descriptor could not be read"
    return descriptor_issue(sd, current_user_sid())
