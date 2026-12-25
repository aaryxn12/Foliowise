"""The web API, called the way the frontend will call it (no server needed).

FastAPI's TestClient sends real HTTP requests to the app in memory. The LLM is never
called: an empty notes box skips rule extraction, one test swaps extract_rules out,
and the chat tests give the agent a scripted fake LLM through dependency_overrides.
"""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from agent.graph import build_graph
from agent.rules import ExtractedRules
from api import sessions as sessions_module
from api.main import app, chat_limiter, get_graph, plan_limiter, session_limiter
from tests.fake_llm import scripted, tool_call
from tests.sample_forms import priya

client = TestClient(app)


def priya_json(**changes) -> dict:
    """Priya's form as the JSON the frontend will send."""
    return priya(**changes).model_dump(mode="json")


def use_llm_replies(*replies: AIMessage) -> None:
    """Give the API an agent whose LLM answers with `replies`, in order."""
    graph = build_graph(model=scripted(*replies))
    app.dependency_overrides[get_graph] = lambda: graph


@pytest.fixture(autouse=True)
def fake_agent():
    """Every test gets an agent with a fake LLM and fresh rate limits."""
    use_llm_replies()
    for limiter in (session_limiter, plan_limiter, chat_limiter):
        limiter.reset()
    yield
    app.dependency_overrides.clear()


def new_session() -> dict:
    """Headers for a fresh session."""
    response = client.post("/api/sessions")
    assert response.status_code == 201
    return {"X-Session-Id": response.json()["session_id"]}


def session_with_plan(**changes) -> dict:
    """Headers for a session that already has Priya's plan."""
    headers = new_session()
    assert (
        client.post(
            "/api/plans", json=priya_json(**changes), headers=headers
        ).status_code
        == 200
    )
    return headers


def retirement_sip(plan: dict) -> float:
    return next(g for g in plan["goals"] if g["target"]["name"] == "retirement")[
        "funding"
    ]["monthly_sip"]


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_sessions_are_unique():
    assert new_session() != new_session()


def test_create_plan_returns_priyas_plan():
    response = client.post("/api/plans", json=priya_json(), headers=new_session())
    assert response.status_code == 200
    body = response.json()
    assert body["plan"]["affordability"]["sip_needed"] == pytest.approx(79_059, abs=1)
    assert [goal["target"]["name"] for goal in body["plan"]["goals"]] == [
        "house",
        "retirement",
    ]
    assert body["rules"]["excluded_categories"] == []


def test_plan_needs_a_session():
    assert client.post("/api/plans", json=priya_json()).status_code == 422  # no header
    unknown = {"X-Session-Id": "made-up-id"}
    assert (
        client.post("/api/plans", json=priya_json(), headers=unknown).status_code == 404
    )


def test_invalid_form_gets_422_naming_the_field():
    form = priya_json()
    form["retirement_age"] = 20  # younger than she is now
    response = client.post("/api/plans", json=form, headers=new_session())
    assert response.status_code == 422
    assert "retirement_age" in response.text


def test_unknown_field_is_rejected():
    form = priya_json()
    form["retirment_age"] = 55  # a typo must not be silently ignored
    response = client.post("/api/plans", json=form, headers=new_session())
    assert response.status_code == 422


def test_rules_from_notes_are_applied(monkeypatch):
    # Replace the LLM call with a fixed answer, so the test is fast and repeatable.
    monkeypatch.setattr(
        "api.main.extract_rules",
        lambda notes: ExtractedRules(excluded_categories=["gold"]),
    )
    response = client.post(
        "/api/plans", json=priya_json(notes="no gold please"), headers=new_session()
    )
    assert response.status_code == 200
    body = response.json()
    assert body["rules"]["excluded_categories"] == ["gold"]
    categories = {
        fund["category"]
        for goal in body["plan"]["goals"]
        for fund in goal["sip_funds"] + goal["lumpsum_funds"]
    }
    assert "gold" not in categories


def test_chat_before_plan_is_refused():
    response = client.post("/api/chat", json={"message": "hi"}, headers=new_session())
    assert response.status_code == 409


def test_chat_answers_about_the_sessions_plan():
    use_llm_replies(AIMessage("Your plan needs ₹79,059 a month."))
    headers = session_with_plan()
    response = client.post(
        "/api/chat", json={"message": "Show my plan"}, headers=headers
    )
    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Your plan needs ₹79,059 a month."
    assert body["tool_calls"] == []
    assert body["plan"]["affordability"]["sip_needed"] == pytest.approx(79_059, abs=1)


def test_what_if_changes_the_returned_plan():
    use_llm_replies(
        tool_call("try_what_if", changes={"retirement_age": 58}, reason="Retire at 58"),
        AIMessage("Retiring at 58 lowers your retirement SIP to ₹33,038."),
    )
    headers = session_with_plan()
    response = client.post(
        "/api/chat", json={"message": "What if I retire at 58?"}, headers=headers
    )
    assert response.status_code == 200
    body = response.json()
    assert body["tool_calls"] == ["try_what_if"]
    assert retirement_sip(body["plan"]) == pytest.approx(33_038, abs=1)


def test_empty_message_is_refused():
    response = client.post(
        "/api/chat", json={"message": ""}, headers=session_with_plan()
    )
    assert response.status_code == 422


def test_message_limit(monkeypatch):
    monkeypatch.setattr("api.main.MAX_TURNS", 1)
    use_llm_replies(AIMessage("First answer."), AIMessage("Second answer."))
    headers = session_with_plan()
    assert (
        client.post("/api/chat", json={"message": "one"}, headers=headers).status_code
        == 200
    )
    assert (
        client.post("/api/chat", json={"message": "two"}, headers=headers).status_code
        == 429
    )


def test_sessions_do_not_share_plans():
    use_llm_replies(AIMessage("ok"), AIMessage("ok"))
    priyas = session_with_plan()
    later_retiree = session_with_plan(retirement_age=60)
    first = client.post("/api/chat", json={"message": "plan?"}, headers=priyas).json()
    second = client.post(
        "/api/chat", json={"message": "plan?"}, headers=later_retiree
    ).json()
    assert retirement_sip(first["plan"]) != retirement_sip(second["plan"])


def read_events(response) -> list[tuple[str, dict]]:
    """A Server-Sent Events body as (event name, data) pairs, in order."""
    events = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def stream_chat(message: str, headers: dict):
    return client.post("/api/chat/stream", json={"message": message}, headers=headers)


def test_sse_format():
    from api.main import sse

    assert sse("token", {"text": "Hi"}) == 'event: token\ndata: {"text": "Hi"}\n\n'
    assert (
        sse("token", {"text": "₹79,059"})
        == 'event: token\ndata: {"text": "₹79,059"}\n\n'
    )


def test_stream_sends_the_answer_piece_by_piece():
    use_llm_replies(AIMessage("Your plan needs ₹79,059 a month."))
    response = stream_chat("Show my plan", session_with_plan())
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = read_events(response)
    tokens = [data["text"] for name, data in events if name == "token"]
    assert len(tokens) > 1  # really streamed, not one block
    assert "".join(tokens) == "Your plan needs ₹79,059 a month."
    name, done = events[-1]
    assert name == "done"
    assert done["reply"] == "Your plan needs ₹79,059 a month."


def test_stream_announces_tools_and_ends_with_the_new_plan():
    use_llm_replies(
        tool_call("try_what_if", changes={"retirement_age": 58}, reason="Retire at 58"),
        AIMessage("Retiring at 58 lowers your retirement SIP to ₹33,038."),
    )
    events = read_events(stream_chat("What if I retire at 58?", session_with_plan()))
    names = [name for name, _ in events]
    assert names.index("tool") < names.index("token")  # tool first, then the answer
    assert ("tool", {"name": "try_what_if"}) in events
    name, done = events[-1]
    assert name == "done"
    assert done["tool_calls"] == ["try_what_if"]
    assert retirement_sip(done["plan"]) == pytest.approx(33_038, abs=1)


def test_stream_checks_happen_before_streaming():
    response = stream_chat("hi", new_session())  # no plan yet
    assert response.status_code == 409


def test_stream_reports_a_failure_as_an_error_event():
    use_llm_replies()  # the fake LLM has no replies left, so the agent fails
    response = stream_chat("hi", session_with_plan())
    assert response.status_code == 200  # already streaming when it failed
    name, data = read_events(response)[-1]
    assert name == "error"
    assert "try again" in data["message"]


def test_too_many_sessions_from_one_ip(monkeypatch):
    monkeypatch.setattr(session_limiter, "limit", 2)
    new_session()
    new_session()
    response = client.post("/api/sessions")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "3600"


def test_ip_limit_holds_across_sessions(monkeypatch):
    # The point of an IP limit: a new session doesn't reset it.
    monkeypatch.setattr(chat_limiter, "limit", 1)
    use_llm_replies(AIMessage("ok"))
    assert (
        client.post(
            "/api/chat", json={"message": "hi"}, headers=session_with_plan()
        ).status_code
        == 200
    )
    other_session = session_with_plan()
    assert (
        client.post(
            "/api/chat", json={"message": "hi"}, headers=other_session
        ).status_code
        == 429
    )
