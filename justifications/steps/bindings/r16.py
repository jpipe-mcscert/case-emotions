"""R16 - a run trains and reports its metrics.

Answerability needs both halves: training on the training split, and saying what came out. A run
that trained on `test.csv` would print a fine-looking report, and a run that trained correctly
but printed nothing could not be held to it - so the legs read different artifacts, the entry
point's source for the first and a live run's report for the second.
"""

from __future__ import annotations

import ast

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import report as report_lib


@jpipe_link("r16:s_split")
@jpipe(consume=["entry_points"])
def r16_s_split(entry_points) -> bool:
    """[check] Confront the split each entry point hands to training with train.csv."""
    for source in entry_points.values():
        tree = ast.parse(source)
        # Which local name each split was loaded into: `train = load_split(tier, "train")`.
        loaded: dict[str, str] = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "id", None) == "load_split"
                and node.value.args
                and isinstance(node.value.args[-1], ast.Constant)
                and isinstance(node.targets[0], ast.Name)
            ):
                loaded[node.targets[0].id] = node.value.args[-1].value
        trained_on = {
            node.args[0].id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "attr", None) == "train"
            and node.args
            and isinstance(node.args[0], ast.Name)
        }
        if not trained_on or any(loaded.get(name) != "train" for name in trained_on):
            return False
    return bool(entry_points)


@jpipe_link("r16:s_lines")
@jpipe(consume=["metrics_report"])
def r16_s_lines(metrics_report) -> bool:
    """[check] Check a run's report for the version header and each metric line."""
    return report_lib.names_a_version(metrics_report) and not report_lib.missing_lines(
        metrics_report
    )
