"""How the evals talk to FolioWise: send messages to a fresh agent, collect what it did."""

from dataclasses import dataclass
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.graph import build_graph
from agent.tools import fund_picks
from planner.history import start_history
from planner.inputs import PlanInput
from tests.sample_forms import priya


@dataclass(frozen=True)
class AgentRun:
    """What the agent did for the last message of a case."""

    answer: str
    tool_calls: list[tuple[str, dict]]  # (tool name, arguments), in order
    tool_outputs: list[str]  # what each tool returned, as the LLM saw it
    question: str = ""  # the last message sent, for checks that need it (the judge)


def run_agent(messages: str | list[str], form: PlanInput | None = None) -> AgentRun:
    """Send one message (or several, in order) to a brand-new chat about `form`.

    Each call gets its own thread, so runs never see each other's history.
    """
    if isinstance(messages, str):
        messages = [messages]
    graph = build_graph()
    thread = {"configurable": {"thread_id": str(uuid4())}}
    history = start_history(form or priya(), fund_picks())
    for number, text in enumerate(messages):
        update = {"messages": [HumanMessage(text)]}
        if number == 0:
            update["history"] = history
        state = graph.invoke(update, thread)
    last_turn = state["messages"][
        len(state["messages"]) - turn_length(state["messages"]) :
    ]
    return AgentRun(
        answer=state["messages"][-1].content,
        tool_calls=[
            (call["name"], call["args"])
            for message in last_turn
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        ],
        tool_outputs=[
            message.content for message in last_turn if isinstance(message, ToolMessage)
        ],
        question=messages[-1],
    )


def turn_length(messages: list) -> int:
    """How many messages the last turn added, counting from the last human message."""
    for back, message in enumerate(reversed(messages), start=1):
        if isinstance(message, HumanMessage):
            return back - 1
    return len(messages)
