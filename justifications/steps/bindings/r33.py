"""R33 - a run persists its trained model for reuse.

Writing and reloading are separate claims. A run could call the store and write something
unusable; a model could reload and yet never have been written by the run under argument. So one
leg reads each entry point for the call that persists the fitted pipeline, and the other reloads
what was written and checks it answers identically - without refitting.
"""

from __future__ import annotations

import ast

from jpipe_runner import Fail, Outcome, Pass, strategy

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
    original, reloaded = reloaded_pipeline["original"], reloaded_pipeline["reloaded"]
    if not original:
        return Fail("the run saved no prediction to compare against")
    if len(original) != len(reloaded):
        return Fail(f"the run predicted {len(original)} labels, the reloaded model {len(reloaded)}")
    differing = sum(a != b for a, b in zip(original, reloaded))
    if differing:
        return Fail(f"the reloaded model differs from the run's on {differing} of {len(original)} records")
    return Pass()
