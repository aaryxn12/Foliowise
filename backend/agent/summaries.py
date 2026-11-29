"""Planner results as short, display-ready data for the LLM to read.

Every number is formatted here, in Python, so the LLM only copies it: models
misread long numbers (e.g. 49893481 as "4.9 lakh" instead of "4.99 crore").
"""

from planner.allocation import Allocation
import pandas as pd

from planner.fund_lookup import compare, rank_in_category, short_fund_name
from planner.formatting import format_percent, format_rupees
from planner.history import PlanChange
from planner.inputs import PlanInput
from planner.levers import Lever
from planner.plan import GoalPlan, Plan


def answers_summary(plan_input: PlanInput) -> dict:
    """The user's own answers that the plan depends on, display-ready."""
    answers = {
        "age": plan_input.age,
        "retirement_age": plan_input.retirement_age,
        "retirement_monthly_spend_in_todays_rupees": format_rupees(
            plan_input.retirement_monthly_expense
        ),
        "monthly_sip_budget": format_rupees(plan_input.monthly_sip_budget),
        "lumpsum_available": format_rupees(plan_input.lumpsum),
        "mode": plan_input.mode,
        "excluded_categories": ", ".join(plan_input.excluded_categories) or "none",
        "risk_ceiling": plan_input.max_risk or "none",
    }
    if plan_input.big_goal is not None:
        answers["big_goal"] = plan_input.big_goal.kind
        answers["big_goal_cost_today"] = format_rupees(plan_input.big_goal.cost_today)
        answers["big_goal_years_away"] = plan_input.big_goal.years_away
    return answers


def answers_changed(before: PlanInput, after: PlanInput) -> dict:
    """Each answer that differs between two forms, as {"before": ..., "after": ...}."""
    old, new = answers_summary(before), answers_summary(after)
    return {
        key: {"before": old.get(key), "after": new.get(key)}
        for key in old | new
        if old.get(key) != new.get(key)
    }


def mix_summary(allocation: Allocation) -> str:
    """e.g. "70% equity / 25% debt / 5% gold"."""
    return f"{allocation.equity:.0%} equity / {allocation.debt:.0%} debt / {allocation.gold:.0%} gold"


def goal_summary(goal: GoalPlan, *, monthly: bool) -> dict:
    """One goal: what it costs, how it is invested, and what it still needs.

    `monthly` is False in lumpsum-only mode, where the goal shows the extra
    lumpsum it needs instead of a monthly SIP.
    """
    summary = {
        "goal": goal.target.name,
        "years_away": goal.target.years_away,
        "cost_when_due": format_rupees(goal.target.target_amount),  # after inflation
        "mix": mix_summary(goal.mix.allocation),
        "expected_return": format_percent(goal.mix.expected_return),
        "existing_savings_counted": format_rupees(
            goal.savings_at_goal
        ),  # on the goal date
        "new_lumpsum_invested": format_rupees(goal.lumpsum_today),
        "lumpsum_funds": [
            {
                "fund": short_fund_name(item.fund.scheme_name),
                "amount": format_rupees(item.amount),
            }
            for item in goal.lumpsum_funds
        ],
        "crash_test": (
            f"A severe crash after the first year could take "
            f"{format_rupees(goal.crash.value_before)} down to "
            f"{format_rupees(goal.crash.value_after)} ({goal.crash.loss_pct:.0f}% fall)"
        ),
    }
    if monthly:
        summary["monthly_sip"] = format_rupees(goal.funding.monthly_sip)
        summary["monthly_funds"] = [
            {
                "fund": short_fund_name(item.fund.scheme_name),
                "amount": format_rupees(item.amount),
            }
            for item in goal.sip_funds
        ]
    else:
        summary["extra_lumpsum_needed_today"] = format_rupees(
            goal.funding.lumpsum_needed_today
        )
    return summary


def plan_summary(plan: Plan, plan_input: PlanInput) -> dict:
    """The whole plan: the user's answers, risk level, every goal, and whether it fits."""
    summary = {
        "your_answers": answers_summary(plan_input),
        "risk_level": plan.risk.bucket.name.lower(),
        "emergency_fund": (
            "adequate"
            if plan.risk.emergency_fund.is_adequate
            else f"short by {format_rupees(plan.risk.emergency_fund.shortfall)}"
        ),
        "goals": [
            goal_summary(goal, monthly=plan.affordability is not None)
            for goal in plan.goals
        ],
    }
    if plan.affordability is not None:
        affordability = plan.affordability
        summary["total_monthly_sip"] = format_rupees(affordability.sip_needed)
        summary["monthly_budget"] = format_rupees(affordability.sip_affordable)
        summary["fits_budget"] = affordability.is_affordable
        if not affordability.is_affordable:
            summary["monthly_shortfall"] = format_rupees(affordability.shortfall)
    return summary


def change_summary(
    reason: str, change: PlanChange, *, before: PlanInput, after: PlanInput
) -> dict:
    """What a change did: the answers changed, then each goal's SIP now versus before."""
    return {
        "change": reason,
        "answers_changed": answers_changed(before, after),
        "goals": [
            {
                "goal": goal.goal,
                "monthly_sip_now": format_rupees(goal.new_sip),
                "monthly_sip_before": format_rupees(goal.old_sip),
            }
            for goal in change.goals
        ],
        "total_now": format_rupees(change.new_total_sip),
        "total_before": format_rupees(change.old_total_sip),
        **budget_summary(change),
    }


def budget_summary(change: PlanChange) -> dict:
    """The budget, and how far the new total is over it (nothing in lumpsum-only mode)."""
    if change.monthly_budget is None:
        return {}
    return {
        "monthly_budget": format_rupees(change.monthly_budget),
        "fits_budget_now": change.now_affordable,
        "monthly_shortfall_now": format_rupees(change.new_shortfall),
    }


def levers_summary(levers: list[Lever]) -> list[dict]:
    """Each way to close the shortfall, with the total SIP it leads to."""
    return [
        {
            "suggestion": lever.description,
            "total_monthly_sip": format_rupees(lever.monthly_sip),
        }
        for lever in levers
    ]


CATEGORY_LABELS = {
    "large_cap_index": "large cap index",
    "flexi_cap": "flexi cap",
    "mid_cap": "mid cap",
    "small_cap": "small cap",
    "debt": "corporate bond",
    "gold": "gold",
}
ALTERNATIVES_SHOWN = 3


def fund_in_plan(plan: Plan, scheme_code: int) -> list[dict]:
    """Where a fund appears in the plan: each goal, and the rupees going into it."""
    places = []
    for goal in plan.goals:
        for item in goal.sip_funds:
            if item.fund.scheme_code == scheme_code:
                places.append(
                    {"goal": goal.target.name, "monthly": format_rupees(item.amount)}
                )
        for item in goal.lumpsum_funds:
            if item.fund.scheme_code == scheme_code:
                places.append(
                    {"goal": goal.target.name, "lumpsum": format_rupees(item.amount)}
                )
    return places


def fund_summary(fund: pd.Series, scored: pd.DataFrame, plan: Plan) -> dict:
    """One fund's report card: rank, score and its parts, metrics, place in the plan."""
    label = CATEGORY_LABELS[fund["category"]]
    rank, count = rank_in_category(scored, fund["scheme_code"])

    def versus_peers(share: float) -> str:
        return f"as good as or better than {share:.0%} of {label} funds"

    peers = scored[
        (scored["category"] == fund["category"])
        & (scored["scheme_code"] != fund["scheme_code"])
    ].sort_values("score", ascending=False)
    alternatives = [
        {
            "fund": short_fund_name(peer["scheme_name"]),
            "rank": f"{rank_in_category(scored, peer['scheme_code'])[0]} of {count}",
            "score": f"{peer['score']:.0f}/100",
        }
        for _, peer in peers.head(ALTERNATIVES_SHOWN).iterrows()
    ]
    return {
        "fund": short_fund_name(fund["scheme_name"]),
        "category": label,
        "rank": f"{rank} of {count} {label} funds",
        "score": f"{fund['score']:.0f}/100",
        "score_parts": {
            "consistency (35%)": versus_peers(fund["consistency_pct"]),
            "expense ratio (25%)": versus_peers(fund["expense_ratio_pct"]),
            "sharpe ratio (25%)": versus_peers(fund["sharpe_pct"]),
            "worst fall (15%)": versus_peers(fund["max_drawdown_pct"]),
        },
        "consistency": consistency_text(fund),
        "five_year_return": f"{format_percent(fund['cagr_5y'])} a year",
        "volatility": f"{format_percent(fund['volatility_5y'])} a year",
        "sharpe_ratio": f"{fund['sharpe_5y']:.2f}",
        "worst_fall_5y": format_percent(fund["max_drawdown_5y"]),
        "expense_ratio": f"{fund['expense_ratio']:.2f}% a year",
        "in_your_plan": fund_in_plan(plan, fund["scheme_code"]) or "not in your plan",
        "alternatives": alternatives,
        "data_as_of": fund["nav_as_of"],
        **plan_fund_comparison(fund, scored, plan),
    }


def used_in_plan(fund: pd.Series, scored: pd.DataFrame, plan: Plan) -> dict:
    """Which fund the plan actually uses in this fund's category, by name."""
    code = plan_fund_in_category(plan, fund["category"])
    if code is None:
        return {
            "your_plan_uses_in_this_category": "none (the category isn't in the plan)"
        }
    name = scored.loc[scored["scheme_code"] == code, "scheme_name"].iloc[0]
    return {"your_plan_uses_in_this_category": short_fund_name(name)}


def plan_fund_in_category(plan: Plan, category: str) -> int | None:
    """Scheme code of the fund the plan uses in a category, or None if it uses none."""
    for goal in plan.goals:
        for item in (*goal.sip_funds, *goal.lumpsum_funds):
            if item.category == category:
                return item.fund.scheme_code
    return None


def plan_fund_comparison(fund: pd.Series, scored: pd.DataFrame, plan: Plan) -> dict:
    """For a fund the plan doesn't use: how it compares with the one the plan does use
    in the same category, verdicts already decided. Empty for a fund already in the plan.

    Asking about a fund outside the plan is almost always "why not this one?", so the
    comparison comes along even if the LLM doesn't call compare_funds.
    """
    plan_code = plan_fund_in_category(plan, fund["category"])
    if plan_code is None or plan_code == fund["scheme_code"]:
        return {}
    plan_fund = scored[scored["scheme_code"] == plan_code].iloc[0]
    comparison = comparison_summary(fund, plan_fund, scored, plan)
    return {
        "compared_with_your_plan_fund": {
            "your_plan_uses": short_fund_name(plan_fund["scheme_name"]),
            "where_each_fund_is_better": comparison["where_each_fund_is_better"],
            "metrics": comparison["metrics"],
            "how_funds_are_chosen": comparison["how_funds_are_chosen"],
            "can_the_user_switch": CANNOT_SWITCH,
        }
    }


METRIC_FORMATS = {
    "score": lambda value: f"{value:.0f}/100",
    "cagr_5y": lambda value: f"{format_percent(value)} a year",
    "sharpe_5y": lambda value: f"{value:.2f}",
    "max_drawdown_5y": format_percent,
    "volatility_5y": lambda value: f"{format_percent(value)} a year",
    "expense_ratio": lambda value: f"{value:.2f}% a year",
}


CANNOT_SWITCH = (
    "No. FolioWise always uses the top-scoring fund in each category; a single fund "
    "can't be swapped in or left out, so don't offer a what-if for that."
)
SHORT_RECORD_PERIODS = 24  # fewer five-year periods than this: say the record is short


def consistency_text(fund: pd.Series) -> str:
    """Raw consistency, how many periods it rests on, and the value the score uses."""
    periods = int(fund["windows_compared"])
    text = f"beat the typical fund in {fund['consistency']:.0%} of {periods} five-year periods"
    if periods < SHORT_RECORD_PERIODS:
        text += f" (a short record, so the score counts it as {fund['consistency_adjusted']:.0%})"
    return text


def shown(column: str, fund: pd.Series) -> str:
    """One fund's value for a compared metric, formatted for the LLM."""
    if column == "consistency_adjusted":
        return consistency_text(fund)
    return METRIC_FORMATS[column](fund[column])


def comparison_summary(
    first: pd.Series, second: pd.Series, scored: pd.DataFrame, plan: Plan
) -> dict:
    """Two funds side by side, metric by metric, with the better one already decided."""
    names = {
        "first": short_fund_name(first["scheme_name"]),
        "second": short_fund_name(second["scheme_name"]),
    }
    names["tie"] = "tie"

    def described(fund: pd.Series) -> dict:
        rank, count = rank_in_category(scored, fund["scheme_code"])
        label = CATEGORY_LABELS[fund["category"]]
        return {
            "fund": short_fund_name(fund["scheme_name"]),
            "rank": f"{rank} of {count} {label} funds",
            "in_your_plan": fund_in_plan(plan, fund["scheme_code"])
            or "not in your plan",
        }

    rows = compare(first, second)
    wins = {
        names[side]: [row["metric"] for row in rows if row["better"] == side]
        for side in ("first", "second")
    }
    return {
        "funds": [described(first), described(second)],
        **used_in_plan(first, scored, plan),
        "can_the_user_switch": CANNOT_SWITCH,
        "where_each_fund_is_better": wins,  # mention both sides, not only the winner's
        "metrics": [
            {
                "metric": row["metric"],
                names["first"]: shown(row["column"], first),
                names["second"]: shown(row["column"], second),
                "better": names[row["better"]],
            }
            for row in rows
        ],
        "how_funds_are_chosen": (
            "Within a category the fund with the highest overall score is used. The score "
            "weighs consistency 35%, expense ratio 25%, Sharpe ratio 25% and worst fall 15%; "
            "past return alone is not scored."
        ),
        "data_as_of": first["nav_as_of"],
    }
