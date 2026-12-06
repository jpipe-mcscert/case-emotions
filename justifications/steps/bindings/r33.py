"""R33 - a run persists its trained model for reuse.

Writing and reloading are separate claims. A run could call the store and write something
unusable; a model could reload and yet never have been written by the run under argument. So one
leg reads each entry point for the call that persists the fitted pipeline, and the other reloads
what was written and checks it answers identically - without refitting.
"""

from __future__ import annotations

import ast

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import fixtures

#: The call that writes the fitted pipeline out.
PERSIST_CALL: str = "save"


@strategy("r33:s_call", consumes=["entry_points"])
def r33_s_call(entry_points: dict) -> Outcome:
    """[check] Scan each entry point for the call that writes the fitted pipeline."""
    if not entry_points:
        return Fail("no entry point to read")
    for name, source in sorted(entry_points.items()):
        called = {
            node.func.attr
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        if PERSIST_CALL not in called:
            return Fail(f"{name} never calls {PERSIST_CALL}()")
    return Pass()


@strategy("r33:s_compare", consumes=["reloaded_pipeline"])
def r33_s_compare(reloaded_pipeline: dict) -> Outcome:
    """[check] Compare a reloaded model's predictions with the original run's."""
    # The run scored its in-memory model and recorded the scores; a reloaded model that predicts
    # what the original did scores the same, to the fixtures' precision.
    recorded, rescored = reloaded_pipeline["recorded"], reloaded_pipeline["rescored"]
    differing = {
        name: (recorded[name], value)
        for name, value in rescored.items()
        if recorded[name] is None or not fixtures.agrees(value, recorded[name])
    }
    if differing:
        return Fail(f"the reloaded model scores differently (recorded, reloaded): {differing}")
    return Pass()
