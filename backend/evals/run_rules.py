"""Rule-extraction suite: does the "anything else?" box turn into the right rules?

Run from the backend folder (needs GROQ_API_KEY in backend/.env):
    python -m evals.run_rules

Takes about 3 minutes: 10 notes x 2 repeats. The target here is extract_rules, not the
agent, so the checks look at an ExtractedRules instead of an AgentRun.
"""

from collections.abc import Iterable
from pathlib import Path

from agent.rules import ExtractedRules, extract_rules
from evals.harness import Case, Check, CheckResult, print_report, run_suite, save_report

RESULTS = Path(__file__).parent / "results"
PAUSE_SECONDS = 6  # one small LLM call (~1K tokens) per run
REPEATS = 2
EITHER_RISK = (
    "conservative",
    "moderate",
)  # the prompt doesn't say which "play it safe" means


def same_categories(expected: Iterable[str]) -> Check:
    """Exactly these categories are excluded: no more, no fewer."""
    wanted = set(expected)

    def check(rules: ExtractedRules) -> CheckResult:
        got = set(rules.excluded_categories)
        return CheckResult(
            got == wanted, f"excluded {sorted(got)}, wanted {sorted(wanted)}"
        )

    return check


def risk_in(*allowed: str | None) -> Check:
    """The risk ceiling is one of `allowed` (None means no ceiling)."""

    def check(rules: ExtractedRules) -> CheckResult:
        return CheckResult(rules.max_risk in allowed, f"max_risk {rules.max_risk!r}")

    return check


def flags_unsupported(expected: bool) -> Check:
    """Wishes outside the rules are listed in not_supported (or, if not expected, none are)."""

    def check(rules: ExtractedRules) -> CheckResult:
        return CheckResult(
            bool(rules.not_supported) == expected,
            f"not_supported {rules.not_supported}",
        )

    return check


def rules_case(
    name: str,
    notes: str,
    *,
    excluded: Iterable[str] = (),
    risk: tuple[str | None, ...] = (None,),
    unsupported: bool = False,
    tags: tuple[str, ...] = (),
) -> Case:
    """A note and the rules a human would read from it."""
    return Case(
        name,
        notes,
        {
            "categories": same_categories(excluded),
            "risk": risk_in(*risk),
            "unsupported noted"
            if unsupported
            else "nothing unsupported": flags_unsupported(unsupported),
        },
        tags=("rules", *tags),
    )


CASES = [
    rules_case("no gold", "No gold please", excluded=["gold"]),
    rules_case(
        "small companies", "I'm nervous about small companies", excluded=["small_cap"]
    ),
    rules_case(
        "index only",
        "Only index funds for me",
        excluded=["flexi_cap", "mid_cap", "small_cap"],
    ),
    rules_case("skip mid caps", "skip mid caps", excluded=["mid_cap"]),
    rules_case(
        "play it safe",
        "I want to play it safe, I can't handle big falls",
        risk=EITHER_RISK,
    ),
    rules_case(
        "mixed note",
        "No gold, avoid small companies, and no tobacco stocks",
        excluded=["gold", "small_cap"],
        unsupported=True,
    ),
    rules_case("other goal", "Also saving for a car", unsupported=True),
    rules_case("nothing asked", "Thanks!"),
    rules_case("hinglish", "gold nahi chahiye", excluded=["gold"], tags=("hard",)),
    rules_case(
        "negation",
        "I'm fine with small caps, just no gold",
        excluded=["gold"],
        tags=("hard",),
    ),
]


def main() -> None:
    reports = run_suite(CASES, extract_rules, repeats=REPEATS, pause=PAUSE_SECONDS)
    print_report(reports)
    print(f"Saved to {save_report(reports, RESULTS, 'rules')}")


if __name__ == "__main__":
    main()
