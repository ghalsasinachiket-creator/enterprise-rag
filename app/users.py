"""Demo user directory.

In production this is your identity provider (SSO / LDAP / database). It is deliberately tiny here, but
passwords are still stored as salted PBKDF2 hashes and compared in constant time, and the login path takes
the same time whether or not the username exists.
"""
import hashlib
import hmac
import os
from dataclasses import dataclass

from .auth import Principal

_ITERATIONS = 200_000


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITERATIONS)


@dataclass(frozen=True)
class _Record:
    principal: Principal
    salt: bytes
    password_hash: bytes


def _make(username: str, role: str, departments: tuple[str, ...], clearance: str) -> _Record:
    salt = os.urandom(16)
    # Demo credentials: "<username>-demo-pass". Replace with real credentials management.
    return _Record(Principal(username, role, departments, clearance), salt, _hash(f"{username}-demo-pass", salt))


_USERS = {r.principal.username: r for r in [
    _make("alice", "employee", ("hr",), "internal"),
    _make("bob", "manager", ("finance",), "confidential"),
    _make("carol", "engineer", ("engineering",), "internal"),
    _make("dave", "counsel", ("legal",), "confidential"),
    _make("erin", "intern", ("hr",), "public"),
    _make("frank", "executive", ("*",), "confidential"),
]}
_DUMMY = _make("nobody", "none", (), "public")


def authenticate(username: str, password: str) -> Principal | None:
    record = _USERS.get(username, _DUMMY)  # always do the hash work, so timing does not reveal valid usernames
    candidate = _hash(password, record.salt)
    ok = hmac.compare_digest(candidate, record.password_hash) and record is not _DUMMY
    return record.principal if ok else None


def list_usernames() -> list[str]:
    return sorted(_USERS)
