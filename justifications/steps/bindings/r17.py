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

from types import ModuleType

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import fixtures, report as report_lib

#: The accuracy and macro-F1 floor a version must clear on the test split.
BAR: float = 0.80


@strategy("r17:s_known", consumes=["performance_fixture", "metrics_module"])
def r17_s_known(performance_fixture: tuple, metrics_module: ModuleType) -> Outcome:
    """[check] Confront both metrics on known-answer predictions with the expected scores."""
    for index, (truth, predicted, expected) in enumerate(performance_fixture):
        score = metrics_module.accuracy_f1(truth, predicted)
        if not fixtures.agrees(score.accuracy, expected["accuracy"]):
            return Fail(f"case {index}: accuracy {score.accuracy}, expected {expected['accuracy']}")
        if not fixtures.agrees(score.macro_f1, expected["macro_f1"]):
            return Fail(f"case {index}: macro-F1 {score.macro_f1}, expected {expected['macro_f1']}")
    return Pass()


@strategy("r17:s_bar", consumes=["metrics_report"])
def r17_s_bar(metrics_report: str) -> Outcome:
    """[check] Confront the reported accuracy and macro-F1 with the 0.80 bar."""
    reported = report_lib.values(metrics_report)
    accuracy, macro_f1 = reported.get("accuracy", 0.0), reported.get("macro_f1", 0.0)
    if accuracy >= BAR and macro_f1 >= BAR:
        return Pass()
    return Fail(f"accuracy {accuracy:.3f} / macro-F1 {macro_f1:.3f} below the {BAR} bar")
