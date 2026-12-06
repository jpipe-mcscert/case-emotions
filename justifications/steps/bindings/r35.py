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

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import schema

#: The call that reloads a persisted model instead of fitting a new one.
LOAD_CALL: str = "load"

#: Fitting anything inside the facade would mean it retrains rather than reloads.
TRAINING_CALLS: frozenset[str] = frozenset({"fit", "train"})


@strategy("r35:s_load", consumes=["classify_source"])
def r35_s_load(classify_source: str) -> Outcome:
    """[check] Scan classify.py for the load call and the inputs it accepts."""
    tree = ast.parse(classify_source)
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    if LOAD_CALL not in called:
        return Fail(f"classify.py never calls {LOAD_CALL}()")
    if called & TRAINING_CALLS:
        return Fail(f"classify.py trains: it calls {sorted(called & TRAINING_CALLS)}")
    # The inputs it accepts: every `--flag` it declares, none of them an identity attribute.
    flags = {
        argument.value.lstrip("-").replace("-", "_")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "add_argument"
        for argument in node.args
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
    }
    identity = flags & set(schema.IDENTITY_AXES)
    if identity:
        return Fail(f"classify.py accepts identity inputs {sorted(identity)}")
    return Pass()


@strategy("r35:s_label", consumes=["classify_output"])
def r35_s_label(classify_output: dict) -> Outcome:
    """[check] Confront what classify() returns with a single label from the eight primaries."""
    if not classify_output:
        return Fail("classify returned nothing")
    outside = {v: label for v, label in classify_output.items() if label not in schema.EMOTIONS}
    if outside:
        return Fail(f"classify returned a label outside the eight primaries: {outside}")
    return Pass()
