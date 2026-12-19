"""The web API, called the way the frontend will call it (no server needed).

FastAPI's TestClient sends real HTTP requests to the app in memory. The LLM is
never called: an empty notes box skips it, and one test swaps extract_rules out.
"""

import pytest
from fastapi.testclient import TestClient

from agent.rules import ExtractedRules
from api.main import app
from tests.sample_forms import priya

client = TestClient(app)


def priya_json(**changes) -> dict:
    """Priya's form as the JSON the frontend will send."""
    return priya(**changes).model_dump(mode="json")


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_plan_returns_priyas_plan():
    response = client.post("/api/plans", json=priya_json())
    assert response.status_code == 200
    body = response.json()
    assert body["plan"]["affordability"]["sip_needed"] == pytest.approx(79_059, abs=1)
    assert [goal["target"]["name"] for goal in body["plan"]["goals"]] == [
        "house",
        "retirement",
    ]
    assert body["rules"]["excluded_categories"] == []


def test_invalid_form_gets_422_naming_the_field():
    form = priya_json()
    form["retirement_age"] = 20  # younger than she is now
    response = client.post("/api/plans", json=form)
    assert response.status_code == 422
    assert "retirement_age" in response.text


def test_unknown_field_is_rejected():
    form = priya_json()
    form["retirment_age"] = 55  # a typo must not be silently ignored
    response = client.post("/api/plans", json=form)
    assert response.status_code == 422


def test_rules_from_notes_are_applied(monkeypatch):
    # Replace the LLM call with a fixed answer, so the test is fast and repeatable.
    monkeypatch.setattr(
        "api.main.extract_rules",
        lambda notes: ExtractedRules(excluded_categories=["gold"]),
    )
    response = client.post("/api/plans", json=priya_json(notes="no gold please"))
    assert response.status_code == 200
    body = response.json()
    assert body["rules"]["excluded_categories"] == ["gold"]
    categories = {
        fund["category"]
        for goal in body["plan"]["goals"]
        for fund in goal["sip_funds"] + goal["lumpsum_funds"]
    }
    assert "gold" not in categories
