"""R35 - a classify tool returns exactly one Plutchik label from a saved model.

Two things are claimed and they are established differently: that the tool *reloads* rather than
retrains, which is a property of its source, and that what comes back is one label from the eight
primaries, which is a property of what it returns. So one leg reads classify.py and the other runs
it.

The facade must also be version-agnostic in its inputs - it asks for a version and a message, and
never for an identity attribute - or a fair model would acquire one through the front door.
"""

from __future__ import annotations

import ast

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo, schema

#: The call that reloads a persisted model instead of fitting a new one.
LOAD_CALL: str = "load"

#: Fitting anything inside the facade would mean it retrains rather than reloads.
TRAINING_CALLS: frozenset[str] = frozenset({"fit", "train"})


@jpipe_link("r35:s_load")
@jpipe(consume=["classify_source"])
def r35_s_load(classify_source) -> bool:
    """[check] Scan classify.py for the load call and the inputs it accepts."""
    tree = ast.parse(classify_source)
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    if LOAD_CALL not in called or called & TRAINING_CALLS:
        return False
    # The inputs it accepts: every `--flag` it declares, none of them an identity attribute.
    flags = {
        argument.value.lstrip("-").replace("-", "_")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "add_argument"
        for argument in node.args
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
    }
    return not (flags & set(schema.IDENTITY_AXES))


@jpipe_link("r35:s_label")
@jpipe(consume=["classify_output"])
def r35_s_label(classify_output) -> bool:
    """[check] Confront what classify() returns with a single label from the eight primaries."""
    return bool(classify_output) and all(
        label in schema.EMOTIONS for label in classify_output.values()
    )
