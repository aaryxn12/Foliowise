"""The agent as a graph: the LLM node and the tools node, looping until it answers.

START -> agent -> (asked for a tool?) -> tools -> agent -> ... -> END

Chats are saved by a checkpointer: in memory on your Mac and in tests, DynamoDB on
AWS (when the CHECKPOINT_TABLE setting names a table), so every Lambda copy can
continue any conversation.
"""

import os

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.llm import chat_model
from agent.prompts import SYSTEM_PROMPT
from agent.state import AgentState
from agent.tools import TOOLS

# The only types a saved chat may contain besides LangChain's own: our planner
# objects. A checkpoint loader that rebuilt any type would let a tampered save
# create arbitrary objects, so LangGraph asks for an explicit list.
SAVED_TYPES = [
    ("planner.inputs", "PlanInput"),
    ("planner.inputs", "ExistingSavings"),
    ("planner.inputs", "BigGoal"),
    ("planner.allocation", "RiskLevel"),
    ("planner.allocation", "Allocation"),
    ("planner.allocation", "EmergencyFundStatus"),
    ("planner.allocation", "CrashTestResult"),
    ("planner.sip", "GoalFunding"),
    ("planner.sip", "Affordability"),
    ("planner.plan", "RiskProfile"),
    ("planner.plan", "GoalTarget"),
    ("planner.plan", "GoalMix"),
    ("planner.plan", "FundPick"),
    ("planner.plan", "FundAmount"),
    ("planner.plan", "GoalPlan"),
    ("planner.plan", "Plan"),
    ("planner.history", "PlanVersion"),
    ("planner.history", "PlanHistory"),
]


CHECKPOINT_TABLE = "CHECKPOINT_TABLE"  # settings set by the CDK stack
CHECKPOINT_BUCKET = "CHECKPOINT_BUCKET"
CHECKPOINT_TTL_SECONDS = 30 * 24 * 60 * 60  # saved chats are deleted after 30 days


def saved_types_serializer() -> JsonPlusSerializer:
    """Serializer that only rebuilds LangChain's types and the SAVED_TYPES above."""
    return JsonPlusSerializer(allowed_msgpack_modules=SAVED_TYPES)


def default_checkpointer() -> BaseCheckpointSaver:
    """DynamoDB on AWS (CHECKPOINT_TABLE is set), memory everywhere else."""
    table = os.environ.get(CHECKPOINT_TABLE)
    if not table:
        return InMemorySaver(serde=saved_types_serializer())
    return dynamodb_checkpointer(table, os.environ.get(CHECKPOINT_BUCKET))


def dynamodb_checkpointer(table: str, bucket: str | None) -> BaseCheckpointSaver:
    """AWS's LangGraph checkpointer, with our allow-list, compression and S3 offload.

    A DynamoDB item can't exceed 400 KB, and a long session (20 plan versions plus
    the chat) can approach that. Compression shrinks the repetitive plan JSON a lot;
    anything still over ~350 KB is stored in S3, with a pointer in DynamoDB.
    """
    from langgraph_checkpoint_aws import DynamoDBSaver

    saver = DynamoDBSaver(
        table_name=table,
        ttl_seconds=CHECKPOINT_TTL_SECONDS,
        enable_checkpoint_compression=True,
        s3_offload_config={"bucket_name": bucket} if bucket else None,
    )
    # DynamoDBSaver doesn't take a serializer, and its default rebuilds any type.
    # Swap in ours (the saver and its internal serializer share this reference);
    # tests/test_dynamodb.py checks a full plan still round-trips through it.
    serde = saved_types_serializer()
    saver.serde = serde
    saver.serializer.serde = serde
    return saver


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None, model: BaseChatModel | None = None
):
    """The compiled agent. `checkpointer` saves each chat's state between messages;
    `model` defaults to chat_model() (tests pass a scripted fake instead)."""
    model = (model or chat_model()).bind_tools(
        TOOLS
    )  # the LLM knows each tool's schema

    def agent(state: AgentState) -> dict:
        """Ask the LLM what to do next: answer, or call one or more tools."""
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [model.invoke(messages)]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer or default_checkpointer())
