"""A small, reusable eval harness: run each case several times, score every check, report rates.

It knows nothing about FolioWise or LangChain. A target is any function from a case's
input to an output; a check is any function from that output to a CheckResult. That is
what lets the same harness be reused in other projects.
"""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CheckResult:
    """One check on one run: did it pass, and if not, what was seen."""

    passed: bool
    detail: str = ""  # shown in the report when the check fails


Check = Callable[[Any], CheckResult]


@dataclass(frozen=True)
class Case:
    """One test question and the checks its answer must pass."""

    name: str
    input: Any
    checks: dict[str, Check]  # check name -> check
    tags: tuple[str, ...] = ()  # e.g. ("routing", "numbers"), to group results


@dataclass
class CaseReport:
    """How one case did across all its runs."""

    name: str
    tags: tuple[str, ...]
    runs: int = 0  # runs that produced an output (errors are counted separately)
    errors: list[str] = field(default_factory=list)
    passes: dict[str, int] = field(default_factory=dict)  # check name -> runs passed
    failures: dict[str, list[str]] = field(
        default_factory=dict
    )  # check name -> details

    def rate(self, check: str) -> float:
        """Share of successful runs in which `check` passed (0 if nothing ran)."""
        return self.passes[check] / self.runs if self.runs else 0.0


def run_case(
    case: Case, target: Callable[[Any], Any], repeats: int, pause: float
) -> CaseReport:
    """Run one case `repeats` times. A run that raises is recorded as an error, not a crash."""
    report = CaseReport(
        case.name,
        case.tags,
        passes={name: 0 for name in case.checks},
        failures={name: [] for name in case.checks},
    )
    for _ in range(repeats):
        try:
            output = target(case.input)
        except (
            Exception
        ) as error:  # a failed LLM call is a finding, not a reason to stop
            report.errors.append(f"{type(error).__name__}: {error}")
            continue
        finally:
            time.sleep(pause)  # stay under the LLM provider's rate limit
        report.runs += 1
        for name, check in case.checks.items():
            try:
                result = check(output)
            except Exception as error:  # a check can call an LLM too (the judge)
                report.errors.append(f"check {name!r}: {type(error).__name__}: {error}")
                result = CheckResult(False, "the check itself crashed; see errors")
            if result.passed:
                report.passes[name] += 1
            else:
                report.failures[name].append(result.detail)
    return report


def run_suite(
    cases: list[Case],
    target: Callable[[Any], Any],
    *,
    repeats: int = 3,
    pause: float = 0.0,
) -> list[CaseReport]:
    """Run every case, printing progress, and return the reports."""
    reports = []
    for number, case in enumerate(cases, start=1):
        print(f"[{number}/{len(cases)}] {case.name} ...", flush=True)
        reports.append(run_case(case, target, repeats, pause))
    return reports


def pass_rate(reports: list[CaseReport]) -> float:
    """Share of all check results that passed, across every case and run."""
    passed = sum(sum(report.passes.values()) for report in reports)
    total = sum(report.runs * len(report.passes) for report in reports)
    return passed / total if total else 0.0


def print_report(reports: list[CaseReport]) -> None:
    """A readable summary: each case, each check's pass count, the first failure seen."""
    for report in reports:
        print(
            f"\n{report.name}  ({report.runs} runs"
            + (f", {len(report.errors)} errors)" if report.errors else ")")
        )
        for name, passed in report.passes.items():
            mark = "✓" if passed == report.runs and report.runs else "✗"
            line = f"  {mark} {name:<40} {passed}/{report.runs}"
            if report.failures[name]:
                line += f"   e.g. {report.failures[name][0][:90]}"
            print(line)
        for error in report.errors[:1]:
            print(f"  ! error: {error[:120]}")
    print(f"\nOverall: {pass_rate(reports):.0%} of checks passed")


def save_report(reports: list[CaseReport], folder: Path, label: str) -> Path:
    """Write the reports as JSON, named by time and label, to compare runs later."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y-%m-%d_%H%M}_{label}.json"
    data = {
        "label": label,
        "pass_rate": pass_rate(reports),
        "cases": [asdict(r) for r in reports],
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
