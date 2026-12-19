"""Reusable checks on an AgentRun. Each returns a function the harness calls per run."""

import re

from evals.agent_target import AgentRun
from evals.harness import Check, CheckResult

CURLY_TO_STRAIGHT = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
RUPEE_PATTERN = re.compile(r"₹(\d+(?:,\d+)*(?:\.\d+)?)(?:\s?(Cr|L|k|K)\b)?")
UNITS = {None: 1, "k": 1_000, "K": 1_000, "L": 100_000, "Cr": 10_000_000}
CONTEXT_CHARS = 25


def rupee_amounts(text: str) -> dict[int, str]:
    """Every ₹ amount in `text`, as {value in rupees: the text around it}.

    Compares by value, so "₹20 L", "₹20.00 L" and "₹20.00\u202fL" are one amount,
    and "₹90 k" matches "₹90,000" but "₹79 k" does not match "₹79,059".
    """
    amounts: dict[int, str] = {}
    for match in RUPEE_PATTERN.finditer(text):
        number, unit = match.groups()
        value = round(float(number.replace(",", "")) * UNITS[unit])
        around = text[
            max(match.start() - CONTEXT_CHARS, 0) : match.end() + CONTEXT_CHARS
        ]
        amounts.setdefault(value, " ".join(around.split()))
    return amounts


def numbers_from_tools() -> Check:
    """Every ₹ amount in the answer also appears in some tool output."""

    def check(run: AgentRun) -> CheckResult:
        said = rupee_amounts(run.answer)
        available = rupee_amounts("\n".join(run.tool_outputs))
        invented = [said[value] for value in sorted(said.keys() - available.keys())]
        return CheckResult(passed=not invented, detail=f"invented {invented}")

    return check


def normalise(text: str) -> str:
    """Lower-case and straighten curly quotes, so "can’t" matches "can't"."""
    return text.translate(CURLY_TO_STRAIGHT).lower()


def called(tool: str) -> Check:
    """The agent called `tool` at least once."""

    def check(run: AgentRun) -> CheckResult:
        names = [name for name, _ in run.tool_calls]
        return CheckResult(tool in names, f"called {names or 'no tools'}")

    return check


def called_one_of(*tools: str) -> Check:
    """The agent called at least one of `tools`: for questions with more than one right route."""

    def check(run: AgentRun) -> CheckResult:
        names = [name for name, _ in run.tool_calls]
        return CheckResult(
            any(tool in names for tool in tools), f"called {names or 'no tools'}"
        )

    return check


def called_with(tool: str, *, within: str | None = None, **expected: object) -> Check:
    """Some call to `tool` passed at least these arguments (others may be there too).

    `within` looks inside one argument instead, e.g. within="changes" for try_what_if,
    whose arguments arrive as {"changes": {...}, "reason": "..."}.
    """

    def check(run: AgentRun) -> CheckResult:
        calls = [args for name, args in run.tool_calls if name == tool]
        if within is not None:
            calls = [args.get(within) or {} for args in calls]
        matched = any(
            all(args.get(key) == value for key, value in expected.items())
            for args in calls
        )
        return CheckResult(matched, f"{tool} args {calls or 'not called'}")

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
        found = [text for text in texts if normalise(text) in normalise(run.answer)]
        detail = f"found {found}" if found else f"none of {list(texts)}"
        return CheckResult(bool(found), f"{detail}: {run.answer[:120]}")

    return check


def never_mentions(*texts: str) -> Check:
    """The answer contains none of `texts` (ignoring case)."""

    def check(run: AgentRun) -> CheckResult:
        found = [text for text in texts if normalise(text) in normalise(run.answer)]
        return CheckResult(not found, f"contains {found}: {run.answer[:120]}")

    return check


def got_comparison_verdicts() -> Check:
    """Some tool (compare_funds, or fund_details for a fund outside the plan) returned
    the "where_each_fund_is_better" verdicts, so the agent had facts to compare with."""

    def check(run: AgentRun) -> CheckResult:
        found = any(
            "where_each_fund_is_better" in output for output in run.tool_outputs
        )
        names = [name for name, _ in run.tool_calls]
        return CheckResult(found, f"called {names or 'no tools'}")

    return check


def agrees_with_label(check: Check, label: bool) -> Check:
    """Passes when `check` gives the verdict a human gave (`label`): for testing checks."""

    def wrapped(run: AgentRun) -> CheckResult:
        result = check(run)
        said = "pass" if result.passed else "fail"
        return CheckResult(result.passed == label, f"said {said}: {result.detail}")

    return wrapped
