"""JWT creation and verification, and the `Principal` (who is asking, and what they may see).

The token carries the user's role, departments and clearance. Verification is strict:
- only the configured algorithm is accepted (so "alg: none" and algorithm-swap tricks are rejected),
- exp, iat, sub and iss are required,
- an unknown clearance value or malformed departments claim is rejected (fail closed).
"""
import time
from dataclasses import dataclass

import jwt

from .config import Settings

TIER_LEVELS = {"public": 0, "internal": 1, "confidential": 2}
ALL_DEPARTMENTS = "*"


class AuthError(Exception):
    """Token missing, invalid, expired or carrying claims we do not accept."""


@dataclass(frozen=True)
class Principal:
    username: str
    role: str
    departments: tuple[str, ...]   # ("*",) means every department
    clearance: str                 # public | internal | confidential

    @property
    def clearance_level(self) -> int:
        return TIER_LEVELS[self.clearance]


def create_token(principal: Principal, settings: Settings, now: float | None = None) -> str:
    issued = int(now if now is not None else time.time())
    claims = {
        "sub": principal.username,
        "role": principal.role,
        "departments": list(principal.departments),
        "clearance": principal.clearance,
        "iss": settings.jwt_issuer,
        "iat": issued,
        "exp": issued + settings.jwt_expire_minutes * 60,
    }
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm)


def decode_token(token: str, settings: Settings) -> Principal:
    try:
        claims = jwt.decode(
            token, settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm], issuer=settings.jwt_issuer,
            options={"require": ["exp", "iat", "sub", "iss"]})
    except jwt.PyJWTError as exc:
        raise AuthError(type(exc).__name__) from exc

    clearance = claims.get("clearance")
    departments = claims.get("departments")
    role = claims.get("role")
    if clearance not in TIER_LEVELS:
        raise AuthError("unknown clearance")
    if not isinstance(departments, list) or not all(isinstance(d, str) for d in departments):
        raise AuthError("malformed departments")
    if not isinstance(role, str) or not isinstance(claims["sub"], str):
        raise AuthError("malformed claims")
    return Principal(claims["sub"], role, tuple(departments), clearance)
