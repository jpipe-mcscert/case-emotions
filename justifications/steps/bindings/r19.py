"""R19 - mean distance and severe-error rate are reported on the test split.

Both numbers are readings of the wheel distance, so the correctness leg rests on two things: the
metrics compute what SPECS 4.3 says, and the distance underneath them is the Plutchik one. The
second is R15's claim, and R19 refines its evidence with R15's whole argument rather than
restating it - which is why the node names here are `r19_base`, the argument before the graft.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import fixtures, repo, report as report_lib


@strategy("r19_base:s_known", consumes=["distance_fixture"])
def r19_s_known(distance_fixture: tuple) -> Outcome:
    """[check] Confront distance and severe-error rate on known-answer pairs with expected scores."""
    repo.src_on_path()
    from src.metrics import emotion_distance

    for index, (truth, predicted, expected) in enumerate(distance_fixture):
        scored = emotion_distance(truth, predicted).as_dict()
        wrong = {n: scored[n] for n, v in expected.items() if not fixtures.agrees(scored[n], v)}
        if wrong:
            return Fail(f"case {index}: {wrong}, expected {expected}")
    return Pass()


@strategy("r19_base:s_lines", consumes=["metrics_report"])
def r19_s_lines(metrics_report: str) -> Outcome:
    """[check] Check the report for the mean distance and severe-error rate lines."""
    missing = {"mean_distance", "severe_error_rate"} - set(report_lib.values(metrics_report))
    if missing:
        return Fail(f"the report lacks {sorted(missing)}")
    return Pass()
