"""Reading a compiled jPipe model as a graph.

The queries the step library needs about a ``models/*.json``: which nodes must be bound, which
strategies stand over verdicts rather than facts, and which handles name a node. Shared by
``steps/bindings/structural.py`` (which binds the combining strategies) and ``steps/lib/audit.py``
(which reports what is still unbound), so the two cannot drift apart.

A note on node ids. jPipe unifies a node reached by several paths into ``deployable:unified_N``,
where ``N`` is positional - insert a node and everything after it renumbers. The step library
never writes those. It names a node the way the ``.jd`` does, ``<justification>:<local id>``,
and the runner matches that as a trailing colon-segment suffix of the node's id or one of its
aliases. :func:`handles` is that resolution, used here to audit what a run would bind.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

#: Node types the runner insists on binding; everything else may stay unbound.
EXECUTABLE: frozenset[str] = frozenset({"evidence", "strategy"})


def load(path: Path | str) -> dict[str, Any]:
    """Read a compiled model."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def executable(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Every node the runner requires a binding for."""
    return [e for e in model["elements"] if e["type"] in EXECUTABLE]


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


def handles(element: dict[str, Any]) -> list[str]:
    """The node's own id and every alias it was unified from."""
    return [element["id"], *element.get("aliases", [])]


def resolve(model: dict[str, Any], key: str) -> set[str]:
    """The ids of the nodes a ``@jpipe_link`` key names, by the runner's suffix rule.

    Empty when the key names nothing in this model - which is how one fact can carry a key per
    citing requirement and still bind cleanly in a composed model. More than one is an error the
    runner reports as ambiguous.
    """
    return {
        element["id"]
        for element in model["elements"]
        for handle in handles(element)
        if handle == key or handle.endswith(f":{key}")
    }
