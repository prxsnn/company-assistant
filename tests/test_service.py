import json

import pytest
from fastapi.testclient import TestClient

from company_assistant.answer import ModelError
from company_assistant.assistant import Assistant
from company_assistant.service import Tokens, create_app
from test_answer import Script
from test_library import folder, library  # noqa: F401

TOKENS = Tokens("a-secret-for-the-tests")
ADMIN = {"x-admin-key": "admin-key"}


@pytest.fixture
def web(library, tmp_path):  # noqa: F811
    model = Script()
    app = create_app(
        Assistant(library, model, extra_words=False), TOKENS, "admin-key", tmp_path / "audit.jsonl"
    )
    client = TestClient(app)
    client.model, client.audit = model, tmp_path / "audit.jsonl"
    return client


def as_(person, seconds=60):
    return {"authorization": f"Bearer {TOKENS.sign(person, seconds)}"}


def found(web, person, q):
    return [
        r["id"] for r in web.get("/search", params={"q": q}, headers=as_(person)).json()["results"]
    ]


@pytest.mark.parametrize(
    "token",
    ["", "bo_li", "bo_li.9999999999.", "bo_li.9999999999.abc", "ü.1.é", TOKENS.sign("bo_li", -1),
     TOKENS.sign("bo_li").replace("bo_li", "ana_diaz"), TOKENS.sign("somebody"),
     Tokens("another-secret-here").sign("bo_li")],
)  # fmt: skip
def test_a_missing_old_changed_or_foreign_token_is_refused(web, token):
    headers = {"authorization": f"Bearer {token}".encode()}
    assert web.get("/search", params={"q": "salary"}, headers=headers).status_code == 401
    assert web.post("/ask", json={"question": "salary"}, headers=headers).status_code == 401


def test_the_person_comes_from_the_token_and_not_from_the_request(web):
    body = {"question": "salary bands level 5", "person": "ana_diaz"}
    web.model.replies = ["Kim will get 118k [1]."]
    reply = web.post("/ask", json=body, headers=as_("bo_li")).json()
    assert [s["id"] for s in reply["sources"]] == ["c"]


def test_search_shows_no_scores_and_no_hint_of_hidden_documents(web):
    reply = web.get("/search", params={"q": "salary"}, headers=as_("cy_ono"))
    assert reply.json()["results"] == [] and "readable" not in reply.text
    reply = web.get("/search", params={"q": "travel"}, headers=as_("cy_ono"))
    assert "score" not in reply.text


def test_a_decline_and_a_flagged_answer_say_so(web):
    reply = web.post("/ask", json={"question": "salary of Kim"}, headers=as_("cy_ono")).json()
    assert reply["declined"] and "found nothing" in reply["answer"]
    web.model.replies = ["Above 900 euro [1]."] * 2
    reply = web.post("/ask", json={"question": "travel policy"}, headers=as_("cy_ono")).json()
    assert reply["claims"][0]["problem"] == "not in the cited source: 900"
    counted = web.get("/metrics").text
    assert 'result="declined"} 1.0' in counted and 'result="flagged"} 1.0' in counted


def test_a_model_that_is_down_gives_503(web, monkeypatch):
    async def down(*args):
        raise ModelError("timeout")

    monkeypatch.setattr(web.model, "write", down)
    reply = web.post("/ask", json={"question": "travel policy"}, headers=as_("cy_ono"))
    assert reply.status_code == 503 and "timeout" not in reply.text


def test_changes_need_the_admin_key_and_work_at_once(web):
    new = {"source": "slack", "title": "Rocket", "text": "Launch on Friday.", "readers": ["people"]}
    assert web.put("/documents/e", json=new).status_code == 403
    assert web.put("/documents/e", json=new, headers=as_("ana_diaz")).status_code == 403
    assert web.put("/documents/e", json=new, headers=ADMIN).status_code == 200
    assert found(web, "ana_diaz", "rocket") == ["e"] and found(web, "bo_li", "rocket") == []
    web.put("/documents/e/readers", json={"readers": ["engineering"]}, headers=ADMIN)
    assert found(web, "ana_diaz", "rocket") == [] and found(web, "bo_li", "rocket") == ["e"]
    assert web.delete("/documents/e", headers=ADMIN).json()["removed"] == 1
    assert found(web, "bo_li", "rocket") == []
    assert web.delete("/documents/e", headers=ADMIN).status_code == 404


def test_a_document_without_readers_is_closed_to_everyone(web):
    web.put("/documents/e", json={"source": "s", "title": "Rocket", "text": "x"}, headers=ADMIN)
    assert all(found(web, p, "rocket") == [] for p in ("ana_diaz", "bo_li", "cy_ono"))


def test_the_log_names_the_documents_and_never_their_text(web):
    found(web, "bo_li", "Kim salary")
    line = json.loads(web.audit.read_text())
    assert line["person"] == "bo_li" and line["documents"] == ["c"]
    assert "118k" not in web.audit.read_text()


def test_without_an_admin_key_nobody_is_admin(library, tmp_path):  # noqa: F811
    app = create_app(Assistant(library, Script()), TOKENS, "", tmp_path / "a")
    assert TestClient(app).delete("/documents/a", headers={"x-admin-key": ""}).status_code == 403
