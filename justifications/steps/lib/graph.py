"""Reading a compiled jPipe model as a graph.

The one query the step library needs about a ``models/*.json``: which strategies stand over
verdicts rather than facts. ``steps/bindings/structural.py`` binds those, one step each, for the
model being run.

A note on node ids. jPipe unifies a node reached by several paths into ``deployable:unified_N``,
where ``N`` is positional - insert a node and everything after it renumbers. The hand-written
steps never name those: they give the ids the ``.jd`` uses, ``<justification>:<local id>``, and
jpipe-runner resolves them against each node's id and aliases. Only ``structural.py`` meets a
positional id, and it reads it from the model at import, so it never goes stale.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load(path: Path | str) -> dict[str, Any]:
    """Read a compiled model."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def supporting(model: dict[str, Any]) -> dict[str, set[str]]:
    """For each node, the ids of the nodes that support it - what sits directly below."""
    below: dict[str, set[str]] = defaultdict(set)
    for relation in model["relations"]:
        below[relation["target"]].add(relation["source"])
    return below


def combining_strategies(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Every strategy with no evidence directly below it.

    These combine verdicts instead of judging facts - a requirement's top strategy, and every
    ``assemble``. They carry no check of their own, so they are bound structurally.
    """
    kind = {element["id"]: element["type"] for element in model["elements"]}
    below = supporting(model)
    return [
        element
        for element in model["elements"]
        if element["type"] == "strategy"
        and "evidence" not in {kind.get(node) for node in below[element["id"]]}
    ]
