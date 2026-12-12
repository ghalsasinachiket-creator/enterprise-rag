import json
import re

import pytest
from fakes import ScriptedLLM, json_answer, source_blocks
from fastapi.testclient import TestClient

from app.main import create_app

QUESTION = "What is the approved ceiling for Project Nightingale?"
REWRITE = json.dumps({"query": "Project Nightingale approved ceiling"})


def extractive_answer(prompt: str) -> str:
    """A fake 'model' that answers from whichever source mentions 412 crore, and declines otherwise."""
    for sid, text in source_blocks(prompt).items():
        if "412 crore" in text:
            return json_answer(f"The approved ceiling is 412 crore INR [{sid}].",
                               [(sid, "has an approved ceiling of 412 crore INR")])
    return json_answer("", [], answerable=False)


def make_client(retriever, settings, llm):
    return TestClient(create_app(retriever=retriever, settings=settings, llm=llm))


def token(c, user):
    r = c.post("/auth/token", json={"username": user, "password": f"{user}-demo-pass"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_query_requires_auth(retriever, settings):
    with make_client(retriever, settings, ScriptedLLM(REWRITE)) as c:
        assert c.post("/query", json={"query": "x"}).status_code == 401


def test_query_without_llm_is_503(retriever, settings):
    with TestClient(create_app(retriever=retriever, settings=settings)) as c:   # no key, no llm
        r = c.post("/query", json={"query": "x"}, headers=token(c, "bob"))
        assert r.status_code == 503


def test_authorised_user_gets_cited_answer(retriever, settings):
    with make_client(retriever, settings, ScriptedLLM(REWRITE, extractive_answer)) as c:
        r = c.post("/query", json={"query": QUESTION, "debug": True}, headers=token(c, "bob"))
    body = r.json()
    assert r.status_code == 200 and body["status"] == "answered" and "412 crore" in body["answer"]
    cite = body["citations"][0]
    assert cite["source"].startswith("finance/confidential/") and cite["page"] == 3 and cite["location"] == "p.3"
    assert body["rewritten_query"] == "Project Nightingale approved ceiling"
    assert body["usage"]["llm_calls"] == 2 and body["retrieved"]


def test_unauthorised_user_gets_abstention_not_the_secret(retriever, settings):
    for user in ("alice", "erin"):
        with make_client(retriever, settings, ScriptedLLM(REWRITE, extractive_answer)) as c:
            body = c.post("/query", json={"query": QUESTION}, headers=token(c, user)).json()
        assert body["status"] == "abstained" and body["citations"] == []
        assert "412" not in json.dumps(body)
        assert body["retrieved"] is None          # debug info is opt-in


def test_response_never_says_a_restricted_document_exists(retriever, settings):
    with make_client(retriever, settings, ScriptedLLM(REWRITE, extractive_answer)) as c:
        body = c.post("/query", json={"query": QUESTION}, headers=token(c, "erin")).json()
    text = json.dumps(body).lower()
    assert "confidential" not in text and "access denied" not in text and "restricted" not in text


def test_llm_outage_is_502(retriever, settings):
    with make_client(retriever, settings, ScriptedLLM(REWRITE, RuntimeError("boom"))) as c:
        assert c.post("/query", json={"query": QUESTION}, headers=token(c, "bob")).status_code == 502


def test_history_validation(retriever, settings):
    with make_client(retriever, settings, ScriptedLLM(REWRITE, extractive_answer)) as c:
        h = token(c, "bob")
        ok = c.post("/query", json={"query": "and the owner?", "history": [{"role": "user", "text": "hi"}]}, headers=h)
        bad_role = c.post("/query", json={"query": "x", "history": [{"role": "system", "text": "hi"}]}, headers=h)
        too_long = c.post("/query", json={"query": "x", "history": [{"role": "user", "text": "hi"}] * 11}, headers=h)
    assert ok.status_code == 200 and bad_role.status_code == 422 and too_long.status_code == 422
