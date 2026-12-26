"""Anonymous sessions: one per browser, no login.

The server creates each ID (a random UUID, impossible to guess) and only accepts IDs
it created. The ID travels in the X-Session-Id header, never in the URL, because
URLs end up in logs and browser history, and the ID unlocks the user's plan.
The ID is also the LangGraph thread_id, so the agent's saved chat belongs to it.

Two stores with the same methods: in memory on your Mac and in tests, DynamoDB on
AWS (chosen when the APP_TABLE setting names a table). Every Lambda copy shares the
DynamoDB table, so a session created by one copy is known to all of them.
"""

import os
import time
from typing import Annotated, Protocol
from uuid import uuid4

from fastapi import Header, HTTPException, status

MAX_TURNS = 30  # chat messages per session: caps what one visitor can spend on the LLM
SESSION_TTL_SECONDS = 30 * 24 * 60 * 60  # DynamoDB deletes sessions after 30 days
APP_TABLE = "APP_TABLE"  # setting naming the DynamoDB table, set by the CDK stack


class SessionStore(Protocol):
    """What the API needs from a session store, wherever it keeps sessions."""

    def create(self) -> str:
        """A new session; returns its ID."""
        ...

    def exists(self, session_id: str) -> bool:
        """Whether the server created this session (and it hasn't expired)."""
        ...

    def add_turn(self, session_id: str, max_turns: int) -> bool:
        """Count one chat message, unless the session already has `max_turns`.

        Returns False (and counts nothing) at the limit. Check and count happen as
        one step, so two messages arriving together can't both slip past the limit.
        """
        ...


class InMemorySessionStore:
    """Sessions in a dict: lost on restart, and each server process has its own."""

    def __init__(self) -> None:
        self._turns: dict[str, int] = {}

    def create(self) -> str:
        session_id = str(uuid4())
        self._turns[session_id] = 0
        return session_id

    def exists(self, session_id: str) -> bool:
        return session_id in self._turns

    def add_turn(self, session_id: str, max_turns: int) -> bool:
        if self._turns[session_id] >= max_turns:
            return False
        self._turns[session_id] += 1
        return True


class DynamoDBSessionStore:
    """Sessions as items in a DynamoDB table, shared by every Lambda copy.

    One item per session: {"pk": "session#<id>", "turns": 0, "expires_at": <time>}.
    `expires_at` is the table's TTL attribute: DynamoDB deletes the item after it.
    """

    def __init__(self, table_name: str) -> None:
        import boto3  # only needed on AWS

        self._table = boto3.resource("dynamodb").Table(table_name)

    def create(self) -> str:
        session_id = str(uuid4())
        self._table.put_item(
            Item={
                "pk": f"session#{session_id}",
                "turns": 0,
                "expires_at": int(time.time()) + SESSION_TTL_SECONDS,
            }
        )
        return session_id

    def exists(self, session_id: str) -> bool:
        response = self._table.get_item(Key={"pk": f"session#{session_id}"})
        return "Item" in response

    def add_turn(self, session_id: str, max_turns: int) -> bool:
        from botocore.exceptions import ClientError

        try:
            # "Add 1, but only if it's below the limit": DynamoDB checks and writes
            # in one step, so concurrent requests can't both pass the check.
            self._table.update_item(
                Key={"pk": f"session#{session_id}"},
                UpdateExpression="ADD turns :one",
                ConditionExpression="attribute_exists(pk) AND turns < :max",
                ExpressionAttributeValues={":one": 1, ":max": max_turns},
            )
        except ClientError as error:
            if error.response["Error"]["Code"] == "ConditionalCheckFailedException":
                return False
            raise
        return True


def make_session_store() -> SessionStore:
    """DynamoDB on AWS (APP_TABLE is set), memory everywhere else."""
    table = os.environ.get(APP_TABLE)
    return DynamoDBSessionStore(table) if table else InMemorySessionStore()


sessions = make_session_store()


def current_session(x_session_id: Annotated[str, Header()]) -> str:
    """The caller's session ID, from the X-Session-Id header.

    Used with Depends(): FastAPI runs this before the endpoint, and an unknown or
    missing ID stops the request with 404 / 422 before any endpoint code runs.
    """
    if not sessions.exists(x_session_id):
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, "Unknown session: start a new one"
        )
    return x_session_id
