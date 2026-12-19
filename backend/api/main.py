"""FolioWise's web API: the endpoints the Angular frontend calls.

Run from the backend folder:
    uvicorn api.main:app --reload
then open http://127.0.0.1:8000/docs to try every endpoint in the browser.
"""

from fastapi import FastAPI
from pydantic import BaseModel

from agent.rules import ExtractedRules, apply_rules, extract_rules
from agent.tools import fund_picks
from planner.inputs import PlanInput
from planner.plan import Plan, build_plan

app = FastAPI(title="FolioWise API")


class PlanResponse(BaseModel):
    """A new plan, and the rules read from the form's "anything else?" box."""

    plan: Plan
    rules: ExtractedRules


@app.get("/api/health")
def health() -> dict[str, str]:
    """Is the server up? Used by you now, and by AWS health checks later."""
    return {"status": "ok"}


@app.post("/api/plans")
def create_plan(form: PlanInput) -> PlanResponse:
    """Build a plan from the form. FastAPI has already validated `form` against
    PlanInput, so a bad form never reaches this code: the caller gets a 422 instead.

    A plain `def`, not `async def`: extract_rules waits on the LLM, and FastAPI runs
    plain functions in a thread pool so one slow call doesn't block other users.
    """

    rules = extract_rules(notes=form.notes)
    form = apply_rules(form, rules)
    plan = build_plan(form, fund_picks())
    return PlanResponse(plan=plan, rules=rules)
