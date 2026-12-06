"""R19 - mean distance and severe-error rate are reported on the test split.

Both numbers are readings of the wheel distance, so the correctness leg rests on two things: the
metrics compute what SPECS 4.3 says, and the distance underneath them is the Plutchik one. The
second is R15's claim, and R19 refines its evidence with R15's whole argument rather than
restating it - which is why the node names here are `r19_base`, the argument before the graft.
"""

from __future__ import annotations

from types import ModuleType

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import fixtures, report as report_lib


@strategy("r19_base:s_known", consumes=["distance_fixture", "metrics_module"])
def r19_s_known(distance_fixture: tuple, metrics_module: ModuleType) -> Outcome:
    """[check] Confront distance and severe-error rate on known-answer pairs with expected scores."""
    for index, (truth, predicted, expected) in enumerate(distance_fixture):
        scored = metrics_module.emotion_distance(truth, predicted).as_dict()
        wrong = {n: scored[n] for n, v in expected.items() if not fixtures.agrees(scored[n], v)}
        if wrong:
            return Fail(f"case {index}: {wrong}, expected {expected}")
    return Pass()


@strategy("r19_base:s_lines", consumes=["metrics_report"])
def r19_s_lines(metrics_report: str) -> Outcome:
    """[check] Check the report for the mean distance and severe-error rate lines."""
    missing = report_lib.missing_lines(metrics_report, ("mean_distance", "severe_error_rate"))
    if missing:
        return Fail(f"the report lacks {sorted(missing)}")
    return Pass()
