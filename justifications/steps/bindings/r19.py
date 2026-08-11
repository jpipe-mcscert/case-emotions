"""R19 - mean distance and severe-error rate are reported on the test split.

Both numbers are readings of the wheel distance, so the correctness leg rests on two things: the
metrics compute what SPECS 4.3 says, and the distance underneath them is the Plutchik one. The
second is R15's claim, and R19 refines its evidence with R15's whole argument rather than
restating it - which is why the node names here are `r19_base`, the argument before the graft.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import fixtures, report as report_lib


@jpipe_link("r19_base:s_known")
@jpipe(consume=["distance_fixture"])
def r19_s_known(distance_fixture) -> bool:
    """[check] Confront distance and severe-error rate on known-answer pairs with expected scores."""
    from src.metrics import emotion_distance

    for truth, predicted, expected in distance_fixture:
        scored = emotion_distance(truth, predicted).as_dict()
        if not all(fixtures.agrees(scored[name], value) for name, value in expected.items()):
            return False
    return True


@jpipe_link("r19_base:s_lines")
@jpipe(consume=["metrics_report"])
def r19_s_lines(metrics_report) -> bool:
    """[check] Check the report for the mean distance and severe-error rate lines."""
    reported = report_lib.values(metrics_report)
    return "mean_distance" in reported and "severe_error_rate" in reported
