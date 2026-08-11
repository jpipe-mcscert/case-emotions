"""Reading the report a run prints.

Five requirements read that one artifact - R16 for its shape, R17/R18/R19 for the numbers on
particular lines, R34 for agreement with the persisted record - so the parsing lives here once
and each check asks it a different question. Parsing only: every judgement stays in the strategy
that calls this.

The format is SPECS section 7.3; the lines come from the three ``format_report`` methods in
``src/metrics.py``.
"""

from __future__ import annotations

import re

#: Every metric line a version's report must carry (SPECS section 7.3). The key is the name the
#: assurance case uses; the pattern finds the line and captures its number.
LINES: dict[str, re.Pattern[str]] = {
    "accuracy": re.compile(r"^accuracy:\s+([0-9.]+)", re.MULTILINE),
    "macro_f1": re.compile(r"^macro-F1:\s+([0-9.]+)", re.MULTILINE),
    "flip_rate_overall": re.compile(r"^flip-rate \(overall\):\s+([0-9.]+)", re.MULTILINE),
    "flip_rate_gender": re.compile(r"^\s+gender:\s+([0-9.]+)", re.MULTILINE),
    "flip_rate_ethnicity": re.compile(r"^\s+ethnicity:\s+([0-9.]+)", re.MULTILINE),
    "flip_rate_age_group": re.compile(r"^\s+age_group:\s+([0-9.]+)", re.MULTILINE),
    "mean_distance": re.compile(r"^mean distance:\s+([0-9.]+)", re.MULTILINE),
    "severe_error_rate": re.compile(r"^severe-error rate:\s+([0-9.]+)", re.MULTILINE),
}

#: The header a report opens with, naming the version it came from: `[v2 - fair]`.
VERSION_HEADER = re.compile(r"^\[(v[123]) - .+\]", re.MULTILINE)


def values(report: str) -> dict[str, float]:
    """Every metric the report states, by name. Absent lines are simply absent."""
    found = {}
    for name, pattern in LINES.items():
        match = pattern.search(report)
        if match:
            found[name] = float(match.group(1))
    return found


def missing_lines(report: str) -> set[str]:
    """The metric lines SPECS section 7.3 requires and this report does not carry."""
    return set(LINES) - set(values(report))


def names_a_version(report: str) -> bool:
    """Whether the report opens with a header naming the version that produced it."""
    return VERSION_HEADER.search(report) is not None


def version(report: str) -> str | None:
    """The version the report says it came from, if it says."""
    match = VERSION_HEADER.search(report)
    return match.group(1) if match else None
