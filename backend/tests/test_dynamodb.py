"""The DynamoDB versions of sessions, rate limits and chat memory, against moto.

moto fakes AWS inside the test process: real boto3 calls, no network, no account.
Each test makes two separate objects over the same tables to stand in for two
Lambda copies: what one writes, the other must see.
"""

import boto3
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from moto import mock_aws

from agent.graph import build_graph, dynamodb_checkpointer
from agent.tools import fund_picks
from api.rate_limit import DynamoDBRateLimiter
from api.sessions import DynamoDBSessionStore
from planner.history import PlanHistory, start_history
from tests.fake_llm import scripted, tool_call
from tests.sample_forms import priya

APP_TABLE = "foliowise-app"
CHECKPOINT_TABLE = "foliowise-checkpoints"
BUCKET = "foliowise-checkpoints-offload"


@pytest.fixture(autouse=True)
def aws(monkeypatch):
    """Fake AWS with the same tables and bucket the CDK stack creates."""
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")  # never reaches AWS
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    with mock_aws():
        dynamodb = boto3.client("dynamodb")
        dynamodb.create_table(
            TableName=APP_TABLE,
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        dynamodb.create_table(
            TableName=CHECKPOINT_TABLE,
            KeySchema=[
                {"AttributeName": "PK", "KeyType": "HASH"},
                {"AttributeName": "SK", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "PK", "AttributeType": "S"},
                {"AttributeName": "SK", "AttributeType": "S"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )
        boto3.client("s3").create_bucket(
            Bucket=BUCKET,
            CreateBucketConfiguration={"LocationConstraint": "ap-south-1"},
        )
        yield


# --- sessions ---------------------------------------------------------------


def test_a_session_created_by_one_copy_is_known_to_another():
    first_copy, second_copy = (
        DynamoDBSessionStore(APP_TABLE),
        DynamoDBSessionStore(APP_TABLE),
    )
    session_id = first_copy.create()
    assert second_copy.exists(session_id)
    assert not second_copy.exists("made-up-id")


def test_turns_stop_at_the_limit_across_copies():
    first_copy, second_copy = (
        DynamoDBSessionStore(APP_TABLE),
        DynamoDBSessionStore(APP_TABLE),
    )
    session_id = first_copy.create()
    assert first_copy.add_turn(session_id, max_turns=2)
    assert second_copy.add_turn(session_id, max_turns=2)
    assert not first_copy.add_turn(session_id, max_turns=2)  # third turn refused


def test_an_unknown_session_gets_no_turns():
    assert not DynamoDBSessionStore(APP_TABLE).add_turn("made-up-id", max_turns=30)


# --- rate limits ------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0  # exactly on a minute boundary

    def __call__(self) -> float:
        return self.now


def limiter(
    clock: FakeClock, name: str = "chat", limit: int = 2
) -> DynamoDBRateLimiter:
    return DynamoDBRateLimiter(APP_TABLE, name, limit=limit, window=60, clock=clock)


def test_fixed_window_allows_up_to_the_limit_shared_across_copies():
    clock = FakeClock()
    first_copy, second_copy = limiter(clock), limiter(clock)
    assert first_copy.allow("1.2.3.4")
    assert second_copy.allow("1.2.3.4")
    assert not first_copy.allow("1.2.3.4")
    assert first_copy.allow("5.6.7.8")  # another IP has its own counter


def test_a_new_window_starts_a_new_count():
    clock = FakeClock()
    rate = limiter(clock, limit=1)
    assert rate.allow("ip")
    clock.now += 59
    assert not rate.allow("ip")
    clock.now += 1  # the next minute
    assert rate.allow("ip")


def test_the_boundary_burst_reaches_twice_the_limit():
    # The known weakness of fixed windows: 2 at 0:59, 2 more at 1:00.
    clock = FakeClock()
    rate = limiter(clock, limit=2)
    clock.now += 59
    assert [rate.allow("ip") for _ in range(2)] == [True, True]
    clock.now += 1
    assert [rate.allow("ip") for _ in range(2)] == [True, True]


def test_endpoints_have_separate_counters():
    clock = FakeClock()
    assert limiter(clock, name="chat", limit=1).allow("ip")
    assert limiter(clock, name="plans", limit=1).allow("ip")


# --- chat memory ------------------------------------------------------------


def test_another_copy_continues_the_chat_with_the_changed_plan():
    first_copy = build_graph(
        checkpointer=dynamodb_checkpointer(CHECKPOINT_TABLE, BUCKET),
        model=scripted(
            tool_call(
                "try_what_if", changes={"retirement_age": 58}, reason="Retire at 58"
            ),
            AIMessage("Done."),
        ),
    )
    thread = {"configurable": {"thread_id": "session-1"}}
    first_copy.update_state(thread, {"history": start_history(priya(), fund_picks())})
    first_copy.invoke({"messages": [HumanMessage("What if I retire at 58?")]}, thread)

    # A fresh saver, as on a different Lambda copy: everything comes from DynamoDB.
    second_copy = build_graph(
        checkpointer=dynamodb_checkpointer(CHECKPOINT_TABLE, BUCKET), model=scripted()
    )
    saved = second_copy.get_state(thread).values
    assert isinstance(saved["history"], PlanHistory)  # rebuilt as our type, not a dict
    assert len(saved["history"].versions) == 2
    retirement = saved["history"].current.plan.goals[1]
    assert round(retirement.funding.monthly_sip) == 33_038
    assert [type(m).__name__ for m in saved["messages"]] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
    ]
