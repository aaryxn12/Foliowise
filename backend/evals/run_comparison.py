"""Comparison faithfulness: when the agent compares two funds, does what it says match
the verdicts the tools returned? In milestone 6 it once got a fund's Sharpe ratio and
worst fall the wrong way round; this suite makes sure that can't come back unnoticed.

Run from the backend folder (needs GROQ_API_KEY in backend/.env):
    python -m evals.run_comparison

Takes about 5 minutes: 5 questions x 2 repeats, each an agent call plus a judge call.
The FAITHFUL_COMPARISON rubric is checked against human labels in run_judge_check.
"""

from pathlib import Path

from evals.agent_target import run_agent
from evals.checks import got_comparison_verdicts
from evals.harness import Case, print_report, run_suite, save_report
from evals.judge import judged
from evals.rubrics import FAITHFUL_COMPARISON

RESULTS = Path(__file__).parent / "results"
PAUSE_SECONDS = 25  # a comparison answer is long: ~5K tokens plus the judge's ~2K
REPEATS = 2


def comparison(name: str, question: str) -> Case:
    """The agent must fetch verdicts from a tool, then report them faithfully."""
    return Case(
        name,
        question,
        {
            "got verdicts from a tool": got_comparison_verdicts(),
            "faithful to the verdicts": judged(FAITHFUL_COMPARISON, with_facts=True),
        },
        tags=("comparison",),
    )


CASES = [
    comparison("why not HDFC", "Why not HDFC Flexi Cap instead of Parag Parikh?"),
    comparison("A or B", "Parag Parikh Flexi Cap or HDFC Flexi Cap?"),
    comparison(
        "mid caps", "Is ICICI Prudential Mid Cap better than Edelweiss Mid Cap?"
    ),
    comparison(
        "small caps",
        "Why not Nippon India Small Cap instead of Invesco India Small Cap?",
    ),
    comparison("gold", "Why not SBI Gold Fund instead of Kotak Gold?"),
]


def main() -> None:
    reports = run_suite(CASES, run_agent, repeats=REPEATS, pause=PAUSE_SECONDS)
    print_report(reports)
    print(f"Saved to {save_report(reports, RESULTS, 'comparison')}")


if __name__ == "__main__":
    main()
