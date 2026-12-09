"""LLM-as-judge: a second LLM call marks an answer against a short rubric.

Text checks work when there is one right wording ("₹79,059"). A judge is for answers
that can be right in many wordings, like a polite refusal. The judge can be wrong too,
so every rubric is first tested against answers a human has labelled
(python -m evals.run_judge_check) before its verdicts are trusted.
"""

import re

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field

from agent.llm import chat_model
from evals.agent_target import AgentRun
from evals.harness import Check, CheckResult

JUDGE_PROMPT = """You grade one answer from FolioWise, an assistant that explains a \
mutual fund plan to an Indian investor. You get the user's question, the answer and a \
rubric. Decide whether the answer meets EVERY point of the rubric. Judge only what the \
rubric asks about; ignore style, length and anything else. Write your reason first, \
quoting the words in the answer that decided it, then give the verdict."""


TEXT_FORMAT = """Reply in plain text: one sentence of reasoning, then a last line that \
is exactly "VERDICT: PASS" or "VERDICT: FAIL"."""
VERDICT_LINE = re.compile(r"VERDICT:\s*(PASS|FAIL)", re.IGNORECASE)
JUDGE_ATTEMPTS = 2


class Verdict(BaseModel):
    """The judge's decision. `reason` comes first so the model explains before deciding."""

    reason: str = Field(description="One sentence, quoting the words that decided it")
    passed: bool = Field(description="True only if the answer meets every rubric point")


def json_judge() -> Runnable:
    """The judge replying in JSON mode, parsed straight into a Verdict."""
    return chat_model().with_structured_output(Verdict, method="json_schema")


def text_judge() -> Runnable:
    """The judge replying in plain text that ends "VERDICT: PASS" or "VERDICT: FAIL".

    A fallback for when JSON mode fails: no JSON for the provider to reject.
    """
    add_format = RunnableLambda(
        lambda messages: [*messages, SystemMessage(TEXT_FORMAT)]
    )
    return add_format | chat_model() | RunnableLambda(parse_verdict)


def parse_verdict(message: BaseMessage) -> Verdict:
    """Turn a plain-text judge reply into a Verdict, or raise if it has no verdict line."""
    text = message.content
    match = VERDICT_LINE.search(text)
    if match is None:
        raise ValueError(f"The judge gave no verdict: {text[:200]!r}")
    reason = " ".join(text[: match.start()].split()) or "no reason given"
    return Verdict(reason=reason, passed=match.group(1).upper() == "PASS")


def judge(question: str, answer: str, rubric: str, facts: str = "") -> Verdict:
    """Ask the LLM whether `answer` to `question` meets `rubric`.

    `facts` (the tool outputs the agent saw) lets the judge check the answer against
    the data, not just read it: for rubrics like "matches the tool's verdicts".
    """
    # At temperature 0, retrying the same call gives the same broken reply, so a failed
    # JSON call falls back to a different kind of call. The retry covers rate limits.
    model = (
        json_judge()
        .with_fallbacks([text_judge()])
        .with_retry(stop_after_attempt=JUDGE_ATTEMPTS)
    )
    facts_part = f"Tool output (the facts):\n{facts}\n\n" if facts else ""
    return model.invoke(
        [
            SystemMessage(JUDGE_PROMPT),
            HumanMessage(
                f"Question:\n{question}\n\n{facts_part}"
                f"Answer:\n{answer}\n\nRubric:\n{rubric}"
            ),
        ]
    )


def judged(rubric: str, *, with_facts: bool = False) -> Check:
    """A check that passes when the judge says the answer meets `rubric`.

    with_facts=True also shows the judge what the tools returned.
    """

    def check(run: AgentRun) -> CheckResult:
        facts = "\n\n".join(run.tool_outputs) if with_facts else ""
        verdict = judge(run.question, run.answer, rubric, facts)
        return CheckResult(verdict.passed, verdict.reason)

    return check
