"""Anonymous sessions: one per browser, no login.

The server creates each ID (a random UUID, impossible to guess) and only accepts IDs
it created. The ID travels in the X-Session-Id header, never in the URL, because
URLs end up in logs and browser history, and the ID unlocks the user's plan.
The ID is also the LangGraph thread_id, so the agent's saved chat belongs to it.
In memory for now (lost on restart); DynamoDB replaces this in milestone 9.
"""

from dataclasses import dataclass
from typing import Annotated
from uuid import uuid4

from fastapi import Header, HTTPException, status

MAX_TURNS = 30  # chat messages per session: caps what one visitor can spend on the LLM


@dataclass
class Session:
    """What the server tracks about one browser's session."""

    turns: int = 0  # chat messages sent so far


class SessionStore:
    """The sessions the server has created, by ID."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def create(self) -> str:
        """A new session; returns its ID."""
        session_id = str(uuid4())
        self._sessions[session_id] = Session()
        return session_id

    def get(self, session_id: str) -> Session | None:
        """The session with this ID, or None if the server never created it."""
        return self._sessions.get(session_id)


sessions = SessionStore()


def current_session(x_session_id: Annotated[str, Header()]) -> str:
    """The caller's session ID, from the X-Session-Id header.

    Used with Depends(): FastAPI runs this before the endpoint, and an unknown or
    missing ID stops the request with 404 / 422 before any endpoint code runs.
    """
    if sessions.get(x_session_id) is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, "Unknown session: start a new one"
        )
    return x_session_id
