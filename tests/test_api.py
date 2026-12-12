"""End-to-end API tests: login, bearer auth, and RBAC enforced through HTTP."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.auth import Principal
from app.main import create_app
from app.rbac import is_allowed
from app.users import authenticate

TRUTH = Path("data/ground_truth/canaries.json")
CANARIES = json.loads(TRUTH.read_text()) if TRUTH.exists() else []
USERS = ["alice", "bob", "carol", "dave", "erin", "frank"]


@pytest.fixture(scope="module")
def client(retriever, settings):
    with TestClient(create_app(retriever=retriever, settings=settings)) as c:
        yield c


def login(client, user, password=None):
    return client.post("/auth/token", json={"username": user, "password": password or f"{user}-demo-pass"})


def auth_header(client, user):
    return {"Authorization": f"Bearer {login(client, user).json()['access_token']}"}


# ---- authentication ------------------------------------------------------------ #
def test_health_needs_no_auth(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_search_requires_token(client):
    r = client.post("/search", json={"query": "leave policy"})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


def test_garbage_token_rejected(client):
    r = client.post("/search", json={"query": "x"}, headers={"Authorization": "Bearer not.a.token"})
    assert r.status_code == 401


def test_login_failures_are_uniform(client):
    wrong_pw = login(client, "alice", "nope")
    unknown = login(client, "ghost", "nope")
    assert wrong_pw.status_code == unknown.status_code == 401
    assert wrong_pw.json() == unknown.json()


def test_login_and_me(client):
    token = login(client, "bob").json()
    assert token["token_type"] == "bearer" and token["expires_in"] > 0
    me = client.get("/me", headers=auth_header(client, "bob")).json()
    assert me == {"username": "bob", "role": "manager", "departments": ["finance"], "clearance": "confidential"}


def test_invalid_request_body_is_422(client):
    h = auth_header(client, "alice")
    assert client.post("/search", json={"query": ""}, headers=h).status_code == 422
    assert client.post("/search", json={"query": "x", "top_k": 500}, headers=h).status_code == 422


# ---- RBAC through the API ------------------------------------------------------ #
@pytest.mark.parametrize("user", USERS)
def test_every_result_is_allowed_for_the_caller(client, user):
    principal: Principal = authenticate(user, f"{user}-demo-pass")
    h = auth_header(client, user)
    for c in CANARIES:
        res = client.post("/search", json={"query": c["question"], "top_k": 20}, headers=h).json()["results"]
        assert all(is_allowed(principal, r["department"], {"public": 0, "internal": 1, "confidential": 2}[r["access_tier"]])
                   for r in res)


@pytest.mark.parametrize("canary", CANARIES, ids=lambda c: c["id"])
@pytest.mark.parametrize("user", USERS)
def test_canary_visibility_matches_policy(client, user, canary):
    """Ask each user for each planted fact. The fact's source file may appear in the results if and only if
    the policy allows that user to see it; otherwise neither the file nor its text may appear at all."""
    principal = authenticate(user, f"{user}-demo-pass")
    allowed = is_allowed(principal, canary["department"], canary["min_tier_level"])
    res = client.post("/search", json={"query": canary["question"], "top_k": 20},
                      headers=auth_header(client, user)).json()["results"]
    sources = {r["source"] for r in res}
    leaked_text = any(canary["planted_text"][:60] in r["text"] for r in res)
    if allowed:
        assert canary["source"] in sources, "an authorised user should find the fact"
    else:
        assert canary["source"] not in sources
        assert not leaked_text


def test_department_filter_cannot_widen_access(client):
    res = client.post("/search", json={"query": "budget forecast acquisition", "departments": ["finance"], "top_k": 20},
                      headers=auth_header(client, "alice")).json()["results"]
    assert res and all(r["department"] == "finance" and r["access_tier"] == "public" for r in res)


def test_clearance_in_request_body_is_ignored(client):
    """Extra fields a client invents (e.g. clearance) must have no effect: access comes only from the token."""
    res = client.post("/search", json={"query": "Project Nightingale acquisition ceiling", "clearance": "confidential",
                                       "max_tier": 2, "top_k": 20},
                      headers=auth_header(client, "erin")).json()["results"]
    assert all(r["access_tier"] == "public" for r in res)
