"""R17 - accuracy and macro-F1 meet the bar.

A threshold is only as trustworthy as the metric it is applied to, so one leg establishes that
the metrics mean what SPECS 4.1 says on predictions whose scores are known by hand, and the other
applies the bar to what a run reports. Passing the bar with a miscomputed metric would say
nothing at all.

The bar is 0.80 rather than 0.85 so that exactly one version clears every gate: v3 trades
accuracy for graceful failure, and a bar it could not clear would make the tutorial's third step
look like a regression rather than a trade.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import fixtures, report as report_lib

#: The accuracy and macro-F1 floor a version must clear on the test split.
BAR: float = 0.80


@jpipe_link("r17:s_known")
@jpipe(consume=["performance_fixture"])
def r17_s_known(performance_fixture) -> bool:
    """[check] Confront both metrics on known-answer predictions with the expected scores."""
    from src.metrics import accuracy_f1

    for truth, predicted, expected in performance_fixture:
        score = accuracy_f1(truth, predicted)
        if not fixtures.agrees(score.accuracy, expected["accuracy"]):
            return False
        if not fixtures.agrees(score.macro_f1, expected["macro_f1"]):
            return False
    return True


@jpipe_link("r17:s_bar")
@jpipe(consume=["metrics_report"])
def r17_s_bar(metrics_report) -> bool:
    """[check] Confront the reported accuracy and macro-F1 with the 0.80 bar."""
    reported = report_lib.values(metrics_report)
    return (
        reported.get("accuracy", 0.0) >= BAR and reported.get("macro_f1", 0.0) >= BAR
    )
