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


def original_id(element: dict[str, Any], composed: set[str]) -> str:
    """The id this node had in the model that created it, else its own.

    A composed model's node lists every id it had on the way up - ``se_quality:maintainability:
    assembleStrategy`` has ``maintainability:assembleStrategy`` - and jpipe-runner binds a step
    to a node by its id or an origin's, so a step given the original id binds the node in that
    model and in every model composed from it. The original is the shortest origin that is not
    itself a composed node (``composed``): ``deployable:unified_21`` has ``fates:unified_1``,
    unified in ``fates`` from ``r18:s``, among its origins, and ``r18:s`` is the original.
    """
    origins = [origin["id"] for origin in element.get("origins", [])]
    if not origins:
        return element["id"]
    created = [id_ for id_ in origins if id_ not in composed] or origins
    return min(created, key=lambda id_: (id_.count(":"), id_))


def covering_strategies(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The combining strategies of all ``models``, one per node, under its original id.

    One step per original id, not per id: jpipe-runner refuses a node two steps bind (V02E), and
    binding each model's own ids would bind ``deployable:unified_1`` from ``deployable`` and
    again as ``r29:s``, among its origins. The original ids also cover the models no copy was
    compiled for - ``maintainability``, composed into ``se_quality`` - whose own ids are among
    the origins of the models that were.
    """
    composed = {
        element["id"] for model in models for element in model["elements"] if element.get("origins")
    }
    chosen: dict[str, dict[str, Any]] = {}
    for model in models:
        for element in combining_strategies(model):
            original = original_id(element, composed)
            chosen.setdefault(original, {"id": original, "label": element["label"]})
    return list(chosen.values())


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
