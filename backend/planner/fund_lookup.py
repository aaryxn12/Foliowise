"""Find funds by the loose names people type: "parag parikh", "hdfc mid", "paraag parik".

A fund matches when every word typed is close to some word in its name: the name
word starts with it ("mid" -> "midcap"), or the two are spelled nearly the same
("paraag" -> "parag").
"""

import re
from difflib import SequenceMatcher

import pandas as pd

PLAN_SUFFIX = re.compile(
    r"\s*-\s*direct.*$", re.IGNORECASE
)  # " - Direct Plan - Growth"
FILLER_WORDS = {"fund", "direct", "plan", "growth", "option", "the", "of", "scheme"}
MIN_PREFIX_LENGTH = 3  # "mi" is too short to mean "midcap"
MIN_SIMILARITY = 0.8  # 0.75 would let "golf" match "gold"
MAX_MATCHES = 5


def short_fund_name(scheme_name: str) -> str:
    """A fund name without the plan and option, e.g. "Parag Parikh Flexi Cap Fund"."""
    return PLAN_SUFFIX.sub("", scheme_name)


def name_words(text: str) -> list[str]:
    """Lowercase words of a fund name or query, without punctuation or filler words."""
    words = re.sub(r"[^a-z0-9]+", " ", short_fund_name(text).lower()).split()
    return [word for word in words if word not in FILLER_WORDS]


def word_matches(typed: str, name_word: str) -> bool:
    """Whether a typed word refers to a word in a fund's name."""
    if len(typed) >= MIN_PREFIX_LENGTH and name_word.startswith(typed):
        return True
    return SequenceMatcher(None, typed, name_word).ratio() >= MIN_SIMILARITY


def matches_name(query: list[str], scheme_name: str) -> bool:
    """Whether every typed word matches some word of the fund's name."""
    words = name_words(scheme_name)
    return all(any(word_matches(typed, word) for word in words) for typed in query)


def find_funds(
    scored: pd.DataFrame, query: str, limit: int = MAX_MATCHES
) -> pd.DataFrame:
    """Funds whose names match `query`, best score first (empty if nothing matches)."""
    typed = name_words(query)
    if not typed:
        return scored.iloc[0:0]
    found = scored[scored["scheme_name"].map(lambda name: matches_name(typed, name))]
    return found.sort_values("score", ascending=False).head(limit)


def rank_in_category(scored: pd.DataFrame, scheme_code: int) -> tuple[int, int]:
    """(rank, number of funds) within the fund's category, e.g. (1, 27)."""
    category = scored.loc[scored["scheme_code"] == scheme_code, "category"].iloc[0]
    peers = scored[scored["category"] == category].sort_values("score", ascending=False)
    rank = peers["scheme_code"].tolist().index(scheme_code) + 1
    return rank, len(peers)


# What compare_funds lines up: (label, column in fund_metrics, is a higher value better?).
# Worst fall is negative, so -12% is higher, and better, than -14%.
COMPARED_METRICS = [
    ("overall score", "score", True),
    # the shrunk value the score uses: 100% from only 5 periods counts as about 65%
    ("consistency", "consistency_adjusted", True),
    ("five-year return", "cagr_5y", True),
    ("sharpe ratio", "sharpe_5y", True),
    ("worst fall (5 years)", "max_drawdown_5y", True),
    ("volatility", "volatility_5y", False),
    ("expense ratio", "expense_ratio", False),
]


def better_fund(first: float, second: float, higher_is_better: bool) -> str:
    """Which of two values is better: "first", "second" or "tie"."""
    if first == second:
        return "tie"
    if higher_is_better:
        return "first" if first > second else "second"
    return "first" if first < second else "second"


def compare(first: pd.Series, second: pd.Series) -> list[dict]:
    """Two funds side by side on every COMPARED_METRICS row, with the better one named."""
    return [
        {
            "metric": label,
            "column": column,
            "first": first[column],
            "second": second[column],
            "better": better_fund(first[column], second[column], higher_is_better),
        }
        for label, column, higher_is_better in COMPARED_METRICS
    ]
