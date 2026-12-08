"""Reading a compiled jPipe model as a graph.

The one query the step library needs about the ``models/*.json``: which strategies stand over
verdicts rather than facts. ``steps/bindings/structural.py`` binds those, one step each, across
every compiled model.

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


def names(element: dict[str, Any]) -> set[str]:
    """Every id a step may give to bind this node: its own, its aliases and its origins'."""
    origins = {origin["id"] for origin in element.get("origins", [])}
    return {element["id"], *element.get("aliases", []), *origins}


def covering_strategies(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The combining strategies of all ``models``, each node bound once across them.

    jpipe-runner binds a step to a node by its id, an alias or an origin's id, and refuses a node
    two steps bind (V02E). So a composed model's node is skipped when a smaller model already
    gives it a name: ``r29:s`` from ``r29`` binds ``deployable:unified_1``, whose origins
    include it. Smaller models come first, so each node keeps the most basic name it has.
    """
    bound: set[str] = set()
    chosen: list[dict[str, Any]] = []
    for model in sorted(models, key=lambda model: len(model["elements"])):
        for element in combining_strategies(model):
            if names(element).isdisjoint(bound):
                bound.add(element["id"])
                chosen.append(element)
    return chosen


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
