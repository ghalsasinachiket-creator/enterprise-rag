import time

import jwt
import pytest

from app.auth import AuthError, Principal, create_token, decode_token
from app.config import Settings
from app.users import authenticate

ALICE = Principal("alice", "employee", ("hr",), "internal")


def test_roundtrip(settings):
    assert decode_token(create_token(ALICE, settings), settings) == ALICE


def test_expired_token_rejected(settings):
    old = create_token(ALICE, settings, now=time.time() - 3 * 3600)
    with pytest.raises(AuthError):
        decode_token(old, settings)


def test_wrong_secret_rejected(settings):
    other = Settings(_env_file=None, jwt_secret="a-different-secret-" + "y" * 32)
    with pytest.raises(AuthError):
        decode_token(create_token(ALICE, other), settings)


def test_tampered_payload_rejected(settings):
    """Flip the clearance claim without re-signing: the signature check must fail."""
    import base64, json
    header, payload, sig = create_token(ALICE, settings).split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    claims["clearance"] = "confidential"
    forged = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    with pytest.raises(AuthError):
        decode_token(f"{header}.{forged}.{sig}", settings)


def test_alg_none_rejected(settings):
    claims = {"sub": "alice", "role": "employee", "departments": ["*"], "clearance": "confidential",
              "iss": settings.jwt_issuer, "iat": int(time.time()), "exp": int(time.time()) + 600}
    unsigned = jwt.encode(claims, key=None, algorithm="none")
    with pytest.raises(AuthError):
        decode_token(unsigned, settings)


def test_wrong_algorithm_rejected(settings):
    claims = {"sub": "alice", "role": "employee", "departments": ["hr"], "clearance": "internal",
              "iss": settings.jwt_issuer, "iat": int(time.time()), "exp": int(time.time()) + 600}
    hs512 = jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS512")
    with pytest.raises(AuthError):
        decode_token(hs512, settings)


def test_wrong_issuer_rejected(settings):
    claims = {"sub": "alice", "role": "employee", "departments": ["hr"], "clearance": "internal",
              "iss": "someone-else", "iat": int(time.time()), "exp": int(time.time()) + 600}
    token = jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS256")
    with pytest.raises(AuthError):
        decode_token(token, settings)


@pytest.mark.parametrize("bad", [
    {"clearance": "top-secret"},          # unknown clearance fails closed
    {"departments": "hr"},                # departments must be a list
    {"departments": [1, 2]},
    {"role": None},
])
def test_malformed_claims_rejected(settings, bad):
    claims = {"sub": "alice", "role": "employee", "departments": ["hr"], "clearance": "internal",
              "iss": settings.jwt_issuer, "iat": int(time.time()), "exp": int(time.time()) + 600, **bad}
    token = jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS256")
    with pytest.raises(AuthError):
        decode_token(token, settings)


def test_missing_expiry_rejected(settings):
    claims = {"sub": "alice", "role": "employee", "departments": ["hr"], "clearance": "internal",
              "iss": settings.jwt_issuer, "iat": int(time.time())}
    token = jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS256")
    with pytest.raises(AuthError):
        decode_token(token, settings)


def test_short_jwt_secret_is_refused():
    with pytest.raises(Exception):
        Settings(_env_file=None, jwt_secret="too-short")


def test_authenticate():
    assert authenticate("alice", "alice-demo-pass").clearance == "internal"
    assert authenticate("alice", "wrong") is None
    assert authenticate("alice", "bob-demo-pass") is None
    assert authenticate("nobody", "nobody-demo-pass") is None  # the dummy record can never log in
    assert authenticate("ghost", "anything") is None
