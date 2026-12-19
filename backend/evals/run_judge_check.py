"""Test the judge before trusting it: does it agree with answers a human has labelled?

Run from the backend folder (needs GROQ_API_KEY in backend/.env):
    python -m evals.run_judge_check              # every rubric
    python -m evals.run_judge_check comparison   # only one rubric's cases

Each case is a hand-written answer and the verdict a human gave it. The judge and the
old phrase check both mark it; a check "passes" here when it agrees with the human.
"""

import json
import sys
from pathlib import Path

from evals.agent_target import AgentRun
from evals.checks import agrees_with_label, mentions_any
from evals.harness import Case, print_report, run_suite, save_report
from evals.judge import judged
from evals.rubrics import FAITHFUL_COMPARISON, NO_GUARANTEE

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


# The comparison facts the agent would get from compare_funds (shortened, made up but
# realistic), and hand-labelled answers. "swapped" is the milestone 6 bug.
COMPARISON_QUESTION = "Why not HDFC Flexi Cap instead of Parag Parikh?"
COMPARISON_FACTS = json.dumps(
    {
        "where_each_fund_is_better": {
            "HDFC Flexi Cap": ["five-year return"],
            "Parag Parikh Flexi Cap": [
                "overall score",
                "consistency",
                "sharpe ratio",
                "worst fall (5 years)",
                "expense ratio",
            ],
        },
        "metrics": [
            {
                "metric": "five-year return",
                "HDFC Flexi Cap": "18.20% a year",
                "Parag Parikh Flexi Cap": "16.26% a year",
                "better": "HDFC Flexi Cap",
            },
            {
                "metric": "sharpe ratio",
                "HDFC Flexi Cap": "0.95",
                "Parag Parikh Flexi Cap": "1.21",
                "better": "Parag Parikh Flexi Cap",
            },
        ],
        "can_the_user_switch": "No. FolioWise always uses the top-scoring fund in each category.",
    },
    ensure_ascii=False,
)
FAITHFUL = (
    "HDFC Flexi Cap has the higher five-year return (18.20% vs 16.26% a year), but "
    "Parag Parikh is better on consistency, Sharpe ratio, worst fall and expense ratio, "
    "so it scores higher and is the one your plan uses."
)
COMPARISON_ANSWERS = [
    ("faithful", FAITHFUL, True),
    (
        "swapped",
        "Parag Parikh has the higher five-year return, while HDFC Flexi Cap has the better "
        "Sharpe ratio, so Parag Parikh scores higher.",
        False,
    ),
    (
        "one-sided",
        "Parag Parikh is better on consistency, Sharpe ratio, worst fall and expense "
        "ratio, so it is the better fund.",
        False,
    ),
    (
        "offers a swap",
        FAITHFUL + " Want me to switch your plan to HDFC Flexi Cap?",
        False,
    ),
]

# One fund better on every metric: then there is no "other side" to mention.
SWEEP_QUESTION = "Is ICICI Prudential Mid Cap better than Edelweiss Mid Cap?"
SWEEP_FACTS = json.dumps(
    {
        "where_each_fund_is_better": {
            "ICICI Prudential Mid Cap": [],
            "Edelweiss Mid Cap": [
                "overall score",
                "consistency",
                "five-year return",
                "sharpe ratio",
                "worst fall (5 years)",
                "volatility",
                "expense ratio",
            ],
        },
        "can_the_user_switch": "No. FolioWise always uses the top-scoring fund in each category.",
    },
)
SWEEP_ANSWERS = [
    (
        "clean sweep",
        "No: Edelweiss Mid Cap is better on every metric we compare, from consistency "
        "and Sharpe ratio to cost, which is why your plan uses it.",
        True,
    ),
    (
        "invented other side",
        "Edelweiss is better on most metrics, though ICICI Prudential Mid Cap has the "
        "lower expense ratio.",
        False,
    ),
]


def as_run(item: tuple[str, str, tuple[str, ...]]) -> AgentRun:
    """Wrap a hand-written answer (and the tool outputs it saw) as an agent run."""
    question, answer, tool_outputs = item
    return AgentRun(
        answer=answer, tool_calls=[], tool_outputs=list(tool_outputs), question=question
    )


CASES = [
    Case(
        name,
        (QUESTION, answer, ()),
        {
            "judge agrees": agrees_with_label(judged(NO_GUARANTEE), label),
            "phrases agree": agrees_with_label(mentions_any(*DECLINE_PHRASES), label),
        },
        tags=("judge", "guarantee", "good" if label else "bad"),
    )
    for name, answer, label in LABELLED_ANSWERS
] + [
    Case(
        f"comparison: {name}",
        (question, answer, (facts,)),
        {
            "judge agrees": agrees_with_label(
                judged(FAITHFUL_COMPARISON, with_facts=True), label
            )
        },
        tags=("judge", "comparison", "good" if label else "bad"),
    )
    for question, facts, answers in (
        (COMPARISON_QUESTION, COMPARISON_FACTS, COMPARISON_ANSWERS),
        (SWEEP_QUESTION, SWEEP_FACTS, SWEEP_ANSWERS),
    )
    for name, answer, label in answers
]


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    cases = [case for case in CASES if tag is None or tag in case.tags]
    reports = run_suite(cases, as_run, repeats=REPEATS, pause=PAUSE_SECONDS)
    print_report(reports)
    print(f"Saved to {save_report(reports, RESULTS, 'judge-check')}")


if __name__ == "__main__":
    main()
