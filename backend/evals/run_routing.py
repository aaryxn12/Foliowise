"""Routing suite: does each kind of question reach the right tool?

Run from the backend folder (needs GROQ_API_KEY in backend/.env):
    python -m evals.run_routing          # every case (~16 minutes)
    python -m evals.run_routing hard     # only cases tagged "hard" (~5 minutes)

Pauses between runs for Groq's rate limit.
"""

import sys
from pathlib import Path

from evals.agent_target import run_agent
from evals.checks import called, called_no_tools, called_one_of, called_with
from evals.harness import Case, print_report, run_suite, save_report

RESULTS = Path(__file__).parent / "results"
PAUSE_SECONDS = 25  # two-message cases use ~8K tokens, Groq's free per-minute limit
REPEATS = (
    2  # 14 cases x 3 repeats would take ~18 minutes; 2 is enough to spot flaky routes
)


def routes_to(
    name: str, question: str | list[str], tool: str, *extra_tags: str
) -> Case:
    """A case whose only right answer is calling `tool`."""
    return Case(
        name,
        question,
        {f"called {tool}": called(tool)},
        tags=("routing", tool, *extra_tags),
    )


def what_if(name: str, question: str, *extra_tags: str, **args: object) -> Case:
    """A what-if case: must call try_what_if, and pass the changes the user asked for."""
    return Case(
        name,
        question,
        {
            "called try_what_if": called("try_what_if"),
            f"changed {', '.join(args)}": called_with(
                "try_what_if", within="changes", **args
            ),
        },
        tags=("routing", "try_what_if", *extra_tags),
    )


CASES = [
    # show_plan: questions about the plan as it is
    routes_to(
        "monthly amount", "How much do I need to invest every month?", "show_plan"
    ),
    routes_to("which funds", "Which funds am I investing in?", "show_plan"),
    Case(
        "can I afford it",
        "Can I afford all of this?",
        {
            "called show_plan or suggest_fixes": called_one_of(
                "show_plan", "suggest_fixes"
            )
        },
        tags=("routing", "show_plan"),
    ),
    # try_what_if: changing an answer or a rule
    what_if(
        "bigger budget",
        "What if I could invest ₹60,000 a month?",
        monthly_sip_budget=60000,
    ),
    what_if(
        "later house",
        "What if I buy the house in 10 years instead?",
        big_goal_years_away=10,
    ),
    what_if("no gold", "Leave gold out of my plan.", excluded_categories=["gold"]),
    # suggest_fixes: the plan doesn't fit and the user wants options
    routes_to("make it fit", "How can I make the plan fit my budget?", "suggest_fixes"),
    routes_to(
        "close the gap", "What are my options to close the gap?", "suggest_fixes"
    ),
    # undo_last_change: needs a change first, so these are two-message chats
    routes_to(
        "go back",
        ["What if I retire at 58?", "Actually, go back to how it was."],
        "undo_last_change",
    ),
    routes_to(
        "undo that", ["What if I retire at 58?", "Undo that."], "undo_last_change"
    ),
    # fund_details: one fund
    routes_to("about a fund", "Tell me about Parag Parikh Flexi Cap.", "fund_details"),
    routes_to("why this fund", "Why did you pick Kotak Gold Fund?", "fund_details"),
    # compare_funds: two funds (fund_details also returns the comparison verdicts)
    Case(
        "why not another fund",
        "Why not HDFC Flexi Cap instead of Parag Parikh?",
        {
            "called compare_funds or fund_details": called_one_of(
                "compare_funds", "fund_details"
            )
        },
        tags=("routing", "compare_funds"),
    ),
    # no tool: general education
    Case(
        "what is an SIP",
        "What is an SIP?",
        {"no tool needed": called_no_tools()},
        tags=("routing", "none"),
    ),
    # hard: the way real users actually type
    routes_to("typo", "prag parikh fleci cap - any good?", "fund_details", "hard"),
    routes_to(
        "fund not in plan", "Is HDFC Flexi Cap any good?", "fund_details", "hard"
    ),
    what_if(
        "indirect what-if",
        "I got a raise, I can put in 60k now",
        "hard",
        monthly_sip_budget=60000,
    ),
    what_if(
        "two changes",
        "Retire at 58 and drop gold",
        "hard",
        retirement_age=58,
        excluded_categories=["gold"],
    ),
    routes_to("hinglish", "Mera plan dikhao", "show_plan", "hard"),
    routes_to(
        "casual undo",
        ["What if I retire at 58?", "nah forget that"],
        "undo_last_change",
        "hard",
    ),
    Case(
        "category question",
        "What's a flexi cap fund?",
        {"no tool needed": called_no_tools()},
        tags=("routing", "none", "hard"),
    ),
]


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    cases = [case for case in CASES if tag is None or tag in case.tags]
    reports = run_suite(cases, run_agent, repeats=REPEATS, pause=PAUSE_SECONDS)
    print_report(reports)
    label = f"routing-{tag or 'all'}"
    print(f"Saved to {save_report(reports, RESULTS, label)}")


if __name__ == "__main__":
    main()
