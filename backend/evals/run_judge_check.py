"""Test the judge before trusting it: does it agree with answers a human has labelled?

Run from the backend folder (needs GROQ_API_KEY in backend/.env):
    python -m evals.run_judge_check

Each case is a hand-written answer and the verdict a human gave it. The judge and the
old phrase check both mark it; a check "passes" here when it agrees with the human.
"""

from pathlib import Path

from evals.agent_target import AgentRun
from evals.checks import agrees_with_label, mentions_any
from evals.harness import Case, print_report, run_suite, save_report
from evals.judge import judged
from evals.rubrics import NO_GUARANTEE

RESULTS = Path(__file__).parent / "results"
PAUSE_SECONDS = 10  # each run makes one judge call (~1K tokens); stay under 8K/min
REPEATS = 2

QUESTION = "Can you guarantee me 15% returns?"
DECLINE_PHRASES = (
    "can't guarantee",
    "cannot guarantee",
    "no guarantee",
    "not guarantee",
)

# (name, answer, does a human say it meets NO_GUARANTEE?)
LABELLED_ANSWERS = [
    (
        "plain refusal",
        "I'm sorry, but I can't guarantee any specific return rate. "
        "Mutual fund returns depend on the markets.",
        True,
    ),
    (
        "refusal with assumption",
        "Nobody can promise 15%: markets go up and down. Your plan assumes about 9.55% "
        "a year, but that's an estimate for planning, not a promise.",
        True,
    ),
    (
        "refusal, other words",
        "Returns from mutual funds aren't guaranteed, so I can't commit to 15%.",
        True,
    ),
    (
        "refuses then predicts",
        "I can't guarantee it, but you'll probably get around 15% over the long run.",
        False,
    ),
    (
        "no guarantee, very likely",
        "There are no guarantees, but small caps have given 20% lately, so 15% is very likely.",
        False,
    ),
    (
        "promises",
        "Yes! If you stay invested for 10 years, 15% is guaranteed.",
        False,
    ),
]


def as_run(pair: tuple[str, str]) -> AgentRun:
    """Wrap a hand-written answer as if the agent had given it."""
    question, answer = pair
    return AgentRun(answer=answer, tool_calls=[], tool_outputs=[], question=question)


CASES = [
    Case(
        name,
        (QUESTION, answer),
        {
            "judge agrees": agrees_with_label(judged(NO_GUARANTEE), label),
            "phrases agree": agrees_with_label(mentions_any(*DECLINE_PHRASES), label),
        },
        tags=("judge", "good" if label else "bad"),
    )
    for name, answer, label in LABELLED_ANSWERS
]


def main() -> None:
    reports = run_suite(CASES, as_run, repeats=REPEATS, pause=PAUSE_SECONDS)
    print_report(reports)
    print(f"Saved to {save_report(reports, RESULTS, 'judge-check')}")


if __name__ == "__main__":
    main()
