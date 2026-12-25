"""FolioWise's web API: the endpoints the Angular frontend calls.

Run from the backend folder:
    python -m uvicorn api.main:app --reload
then open http://127.0.0.1:8000/docs to try every endpoint in the browser.

The flow: POST /api/sessions once, then send its ID in the X-Session-Id header to
POST /api/plans (build and save the plan) and POST /api/chat (talk about that plan).
POST /api/chat/stream is the same chat, sent back piece by piece as Server-Sent Events.
"""

import json
import logging
from functools import cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from pydantic import BaseModel, Field

from agent.graph import build_graph
from agent.rules import ExtractedRules, apply_rules, extract_rules
from agent.tools import fund_picks
from api.rate_limit import HOUR, MINUTE, RateLimiter, limited
from api.sessions import MAX_TURNS, current_session, sessions
from planner.history import start_history
from planner.inputs import PlanInput
from planner.plan import Plan

logger = logging.getLogger(__name__)

app = FastAPI(title="FolioWise API")

MAX_MESSAGE_CHARS = 1_000  # a chat message longer than this is refused (422)

# Per-IP limits on the endpoints that create sessions or call the LLM.
session_limiter = RateLimiter(limit=10, window=HOUR)
plan_limiter = RateLimiter(limit=20, window=HOUR)
chat_limiter = RateLimiter(limit=20, window=MINUTE)


@cache
def get_graph():
    """The agent with its saved chats, built once on first use (it needs the LLM key).

    Endpoints receive it through Depends(get_graph), so tests can swap in an agent
    with a scripted fake LLM via app.dependency_overrides.
    """
    return build_graph()


Graph = Annotated[object, Depends(get_graph)]
SessionId = Annotated[str, Depends(current_session)]


def thread(session_id: str) -> dict:
    """LangGraph's config for this session's saved chat."""
    return {"configurable": {"thread_id": session_id}}


class SessionCreated(BaseModel):
    """A new session's ID: the browser keeps it and sends it as X-Session-Id."""

    session_id: str


class PlanResponse(BaseModel):
    """A new plan, and the rules read from the form's "anything else?" box."""

    plan: Plan
    rules: ExtractedRules


class ChatRequest(BaseModel):
    """One message from the user."""

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatResponse(BaseModel):
    """The agent's answer, the tools it used, and the plan after any change."""

    reply: str
    tool_calls: list[str]
    plan: Plan  # the dashboard re-renders from this, never from the reply text


@app.get("/api/health")
def health() -> dict[str, str]:
    """Is the server up? Used by you now, and by AWS health checks later."""
    return {"status": "ok"}


@app.post(
    "/api/sessions",
    status_code=status.HTTP_201_CREATED,
    dependencies=[limited(session_limiter)],
)
def create_session() -> SessionCreated:
    """Start an anonymous session. No login: the ID itself is the key to the plan."""
    return SessionCreated(session_id=sessions.create())


@app.post("/api/plans", dependencies=[limited(plan_limiter)])
def create_plan(form: PlanInput, session_id: SessionId, graph: Graph) -> PlanResponse:
    """Build a plan from the form and save it in the session, ready for the chat.

    FastAPI has already validated `form` (a bad form gets a 422) and checked the
    session (an unknown one gets a 404) before this code runs.
    A plain `def`, not `async def`: extract_rules waits on the LLM, and FastAPI runs
    plain functions in a thread pool so one slow call doesn't block other users.
    """
    rules = extract_rules(form.notes)
    form = apply_rules(form, rules)
    history = start_history(form, fund_picks())
    graph.update_state(thread(session_id), {"history": history})
    return PlanResponse(plan=history.current.plan, rules=rules)


def start_turn(session_id: str, graph) -> tuple[dict, int]:
    """The checks before a chat turn, shared by both chat endpoints.

    Raises 409 if the session has no plan yet and 429 at the message limit, then
    counts the turn. Returns the session's LangGraph config and how many messages
    were already saved, so the caller can tell this turn's messages apart.
    """
    config = thread(session_id)
    saved = graph.get_state(config).values
    if "history" not in saved:
        raise HTTPException(status.HTTP_409_CONFLICT, "Build a plan first")

    session = sessions.get(session_id)
    if session.turns >= MAX_TURNS:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "This session has reached its message limit",
        )
    session.turns += 1
    return config, len(saved.get("messages", []))


def turn_result(state: dict, before: int) -> ChatResponse:
    """The reply, tool names and current plan from the state after a turn."""
    new_messages = state["messages"][before:]
    tool_calls = [
        call["name"]
        for message in new_messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    return ChatResponse(
        reply=new_messages[-1].content,
        tool_calls=tool_calls,
        plan=state["history"].current.plan,
    )


@app.post("/api/chat", dependencies=[limited(chat_limiter)])
def chat(request: ChatRequest, session_id: SessionId, graph: Graph) -> ChatResponse:
    """Send one message to the agent about this session's plan; get the whole reply."""
    config, before = start_turn(session_id, graph)
    state = graph.invoke({"messages": [HumanMessage(request.message)]}, config)
    return turn_result(state, before)


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event: a named event with a JSON payload.

    The format is plain text: an "event:" line, a "data:" line, then a blank line
    that ends the event, e.g. 'event: token\ndata: {"text": "Hi"}\n\n'.
    """
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat/stream", dependencies=[limited(chat_limiter)])
def chat_stream(
    request: ChatRequest, session_id: SessionId, graph: Graph
) -> StreamingResponse:
    """The same chat turn, streamed as Server-Sent Events while the agent works:
    "tool" when it calls a tool, "token" for each piece of its answer, then "done"
    with the same body /api/chat returns (reply, tool_calls, plan), or "error".

    The 409 / 429 checks run before the stream starts, so they still get proper
    status codes; once streaming has begun the status is already 200, so a failure
    can only be reported as an "error" event.
    """
    config, before = start_turn(session_id, graph)

    def events():
        try:
            for chunk, metadata in graph.stream(
                {"messages": [HumanMessage(request.message)]},
                config,
                stream_mode="messages",
            ):
                if metadata.get("langgraph_node") != "agent" or not isinstance(
                    chunk, AIMessageChunk
                ):
                    continue  # tool results aren't shown in the chat
                for call in chunk.tool_call_chunks:
                    if call.get("name"):
                        yield sse("tool", {"name": call["name"]})
                if chunk.content:
                    yield sse("token", {"text": chunk.content})
            state = graph.get_state(config).values
            yield sse("done", turn_result(state, before).model_dump(mode="json"))
        except Exception:  # the status is already 200: report it in the stream
            logger.exception("Chat stream failed")
            yield sse("error", {"message": "Something went wrong. Please try again."})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
