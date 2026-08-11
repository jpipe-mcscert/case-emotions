"""R33 - a run persists its trained model for reuse.

Writing and reloading are separate claims. A run could call the store and write something
unusable; a model could reload and yet never have been written by the run under argument. So one
leg reads each entry point for the call that persists the fitted pipeline, and the other reloads
what was written and checks it answers identically - without refitting.
"""

from __future__ import annotations

import ast

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

#: The call that writes the fitted pipeline out.
PERSIST_CALL: str = "save"


@jpipe_link("r33:s_call")
@jpipe(consume=["entry_points"])
def r33_s_call(entry_points) -> bool:
    """[check] Scan each entry point for the call that writes the fitted pipeline."""
    for source in entry_points.values():
        called = {
            node.func.attr
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        if PERSIST_CALL not in called:
            return False
    return bool(entry_points)


@jpipe_link("r33:s_compare")
@jpipe(consume=["reloaded_pipeline"])
def r33_s_compare(reloaded_pipeline) -> bool:
    """[check] Compare a reloaded model's predictions with the original run's."""
    return (
        bool(reloaded_pipeline["original"])
        and reloaded_pipeline["original"] == reloaded_pipeline["reloaded"]
    )
