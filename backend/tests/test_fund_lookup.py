import pandas as pd
import pytest

from planner.fund_lookup import (
    find_funds,
    name_words,
    rank_in_category,
    short_fund_name,
    word_matches,
)

SCORED = pd.DataFrame(
    [
        (1, "Parag Parikh Flexi Cap Fund - Direct Plan - Growth", "flexi_cap", 92.0),
        (2, "HDFC Flexi Cap Fund - Direct Plan - Growth", "flexi_cap", 81.0),
        (3, "HDFC Mid Cap Fund - Direct Plan - Growth", "mid_cap", 91.0),
        (4, "Union Midcap Fund - Direct Plan - Growth Option", "mid_cap", 40.0),
        (5, "HDFC Gold ETF Fund of Fund - Direct Plan", "gold", 66.0),
        (6, "Kotak Gold Fund - Direct Plan - Growth", "gold", 78.0),
        (7, "UTI Nifty 50 Index Fund - Direct Plan - Growth", "large_cap_index", 75.0),
    ],
    columns=["scheme_code", "scheme_name", "category", "score"],
)


def names(found: pd.DataFrame) -> list[str]:
    return [short_fund_name(name) for name in found["scheme_name"]]


# --- Cleaning names -------------------------------------------------------------------


def test_name_words_drops_the_plan_punctuation_and_filler():
    assert name_words("Parag Parikh Flexi Cap Fund - Direct Plan - Growth") == [
        "parag",
        "parikh",
        "flexi",
        "cap",
    ]
    assert name_words("UTI Nifty 50 Index Fund") == ["uti", "nifty", "50", "index"]


# --- One word against one word ------------------------------------------------------


@pytest.mark.parametrize(
    "typed, name_word, expected",
    [
        ("parag", "parag", True),  # same word
        ("paraag", "parag", True),  # typo
        ("parik", "parikh", True),  # typo / cut short
        ("mid", "midcap", True),  # start of the word
        ("flex", "flexi", True),  # start of the word
        ("mi", "midcap", False),  # too short to count as a start
        ("gold", "golf", False),  # different words, 0.75 similar
        ("hdfc", "hsbc", False),
    ],
)
def test_word_matches(typed, name_word, expected):
    assert word_matches(typed, name_word) == expected


# --- Finding funds ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "parag parikh",
        "Parag Parikh Flexi Cap",
        "paraag parik",
        "PARAG PARIKH FUND",
        "Parag Parikh Flexi Cap Fund - Direct Plan - Growth",
    ],
)
def test_parag_parikh_is_found_however_it_is_typed(query):
    assert names(find_funds(SCORED, query)) == ["Parag Parikh Flexi Cap Fund"]


def test_a_vague_name_returns_every_match_best_first():
    assert names(find_funds(SCORED, "hdfc")) == [
        "HDFC Mid Cap Fund",  # 91
        "HDFC Flexi Cap Fund",  # 81
        "HDFC Gold ETF Fund of Fund",  # 66
    ]


def test_more_words_narrow_it_down():
    assert names(find_funds(SCORED, "hdfc mid")) == ["HDFC Mid Cap Fund"]


def test_mid_finds_both_spellings_of_mid_cap():
    assert set(names(find_funds(SCORED, "mid cap"))) == {"HDFC Mid Cap Fund"}
    assert "Union Midcap Fund" in names(find_funds(SCORED, "union mid"))


@pytest.mark.parametrize("query", ["reliance bluechip", "", "fund", "golf"])
def test_unknown_or_empty_queries_find_nothing(query):
    assert find_funds(SCORED, query).empty


def test_rank_in_category():
    assert rank_in_category(SCORED, 1) == (1, 2)  # Parag Parikh: best of 2 flexi caps
    assert rank_in_category(SCORED, 2) == (2, 2)
    assert rank_in_category(SCORED, 6) == (1, 2)  # Kotak Gold beats HDFC Gold


# --- Comparing two funds -------------------------------------------------------------

from planner.fund_lookup import COMPARED_METRICS, better_fund, compare  # noqa: E402


@pytest.mark.parametrize(
    "first, second, higher_is_better, expected",
    [
        (0.90, 0.53, True, "first"),  # Sharpe: higher wins
        (0.53, 0.90, True, "second"),
        (-0.1237, -0.1401, True, "first"),  # worst fall: -12% beats -14%
        (0.68, 0.74, False, "first"),  # expense ratio: lower wins
        (0.74, 0.68, False, "second"),
        (0.5, 0.5, True, "tie"),
        (0.5, 0.5, False, "tie"),
    ],
)
def test_better_fund(first, second, higher_is_better, expected):
    assert better_fund(first, second, higher_is_better) == expected


def test_parag_parikh_against_hdfc_flexi_cap():
    """Real figures: HDFC wins on return, Sharpe and worst fall; Parag Parikh on
    consistency, fees, volatility and the overall score."""
    parag = pd.Series(
        {
            "score": 92,
            "consistency_adjusted": 0.89,
            "cagr_5y": 0.1229,
            "sharpe_5y": 0.53,
            "max_drawdown_5y": -0.1401,
            "volatility_5y": 0.1085,
            "expense_ratio": 0.68,
        }
    )
    hdfc = pd.Series(
        {
            "score": 80,
            "consistency_adjusted": 0.55,
            "cagr_5y": 0.1860,
            "sharpe_5y": 0.90,
            "max_drawdown_5y": -0.1237,
            "volatility_5y": 0.1344,
            "expense_ratio": 0.74,
        }
    )
    verdicts = {row["metric"]: row["better"] for row in compare(parag, hdfc)}
    assert verdicts == {
        "overall score": "first",
        "consistency": "first",
        "five-year return": "second",
        "sharpe ratio": "second",
        "worst fall (5 years)": "second",
        "volatility": "first",
        "expense ratio": "first",
    }
    assert len(verdicts) == len(COMPARED_METRICS)


def test_consistency_is_compared_on_the_value_the_score_uses():
    """ICICI: 100% from 5 periods (counted as ~65%) loses to Edelweiss: 90% from 61 (~84%)."""
    icici = pd.Series(
        {
            "score": 72,
            "consistency_adjusted": 0.65,
            "cagr_5y": 0.1626,
            "sharpe_5y": 0.68,
            "max_drawdown_5y": -0.1881,
            "volatility_5y": 0.1437,
            "expense_ratio": 0.86,
        }
    )
    edelweiss = pd.Series(
        {
            "score": 78,
            "consistency_adjusted": 0.84,
            "cagr_5y": 0.1424,
            "sharpe_5y": 0.51,
            "max_drawdown_5y": -0.1790,
            "volatility_5y": 0.1505,
            "expense_ratio": 0.76,
        }
    )
    verdicts = {row["metric"]: row["better"] for row in compare(icici, edelweiss)}
    assert verdicts["consistency"] == "second"
