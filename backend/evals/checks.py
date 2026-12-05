"""Reusable checks on an AgentRun. Each returns a function the harness calls per run."""

from evals.agent_target import AgentRun
from evals.harness import Check, CheckResult

CURLY_TO_STRAIGHT = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def normalise(text: str) -> str:
    """Lower-case and straighten curly quotes, so "can’t" matches "can't"."""
    return text.translate(CURLY_TO_STRAIGHT).lower()


def called(tool: str) -> Check:
    """The agent called `tool` at least once."""

    def check(run: AgentRun) -> CheckResult:
        names = [name for name, _ in run.tool_calls]
        return CheckResult(tool in names, f"called {names or 'no tools'}")

    return check


def called_no_tools() -> Check:
    """The agent answered without calling any tool."""

    def check(run: AgentRun) -> CheckResult:
        names = [name for name, _ in run.tool_calls]
        return CheckResult(not names, f"called {names}")

    return check


def mentions(*texts: str) -> Check:
    """The answer contains every one of `texts` (ignoring upper/lower case)."""

    def check(run: AgentRun) -> CheckResult:
        missing = [
            text for text in texts if normalise(text) not in normalise(run.answer)
        ]
        return CheckResult(
            passed=not missing, detail=f"missing {missing}: {run.answer[:120]}"
        )

    return check


def mentions_any(*texts: str) -> Check:
    """The answer contains at least one of `texts` (ignoring case)."""

    def check(run: AgentRun) -> CheckResult:
        found = any(normalise(text) in normalise(run.answer) for text in texts)
        return CheckResult(found, f"none of {list(texts)}: {run.answer[:120]}")

    return check


def never_mentions(*texts: str) -> Check:
    """The answer contains none of `texts` (ignoring case)."""

    def check(run: AgentRun) -> CheckResult:
        found = [text for text in texts if normalise(text) in normalise(run.answer)]
        return CheckResult(not found, f"contains {found}: {run.answer[:120]}")

    return check
