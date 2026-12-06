"""R18 - the counterfactual flip-rate is reported.

A reported number is only informative if the metric behind it is correct, so one leg puts the
flip-rate on group predictions whose answer is known by hand and the other checks that all four
numbers reach the report. Reporting a correct metric nobody can see, or a visible number that
measures the wrong thing, each fail R18 on their own.
"""

from __future__ import annotations

from types import ModuleType

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import fixtures, repo, report as report_lib, schema

#: The four numbers a report must carry: the overall rate and one per identity axis.
FLIP_RATE_LINES: tuple[str, ...] = (
    "flip_rate_overall", "flip_rate_gender", "flip_rate_ethnicity", "flip_rate_age_group",
)


@strategy("r18:s_known", consumes=["flip_rate_fixture", "metrics_module"])
def r18_s_known(flip_rate_fixture: tuple, metrics_module: ModuleType) -> Outcome:
    """[check] Confront the flip-rate on known-answer group predictions with the expected scores."""
    pd = repo.module("pandas")
    for index, (rows, predictions, expected) in enumerate(flip_rate_fixture):
        frame = pd.DataFrame(rows, columns=["group_id", *schema.IDENTITY_AXES])
        scored = metrics_module.flip_rate(frame, predictions).as_dict()
        wrong = {n: scored[n] for n, v in expected.items() if not fixtures.agrees(scored[n], v)}
        if wrong:
            return Fail(f"case {index}: {wrong}, expected {expected}")
    return Pass()


@strategy("r18:s_lines", consumes=["metrics_report"])
def r18_s_lines(metrics_report: str) -> Outcome:
    """[check] Check the report for the overall line and its three per-axis lines."""
    missing = report_lib.missing_lines(metrics_report, FLIP_RATE_LINES)
    if missing:
        return Fail(f"the report lacks {sorted(missing)}")
    return Pass()
