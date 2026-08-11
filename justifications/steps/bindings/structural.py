"""The strategies that combine verdicts rather than judge facts.

A requirement's argument is `fact -> check -> verdict`, and above the verdicts sits one more
strategy: r13's `s` stands over `sc_gone` and `sc_text`, not over evidence. Every `assemble`
adds another. Those strategies make no check of their own - they hold exactly when their legs
hold - and the runner already enforces that: a failed leg FAILs, its verdict SKIPs, and the
strategy above SKIPs before its code is ever called. So any `all([...])` written here would be
unreachable on failure and trivially true otherwise.

They still have to be *bound* - `UnboundElementValidator` rejects an unbound strategy - so they
are bound here, structurally, in one loop over the model being run. Reading the model rather
than listing nodes means this file covers each goal's own `assemble` nodes with no per-model
code: 47 nodes in `deployable`, one in `efficiency`, and the right ones in between.

`JPIPE_TARGET` names the model under way; `make run-<model>` sets it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable

from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import graph

#: The model being executed. The Makefile sets this per `make run-<model>`.
TARGET: Path = Path(os.environ.get("JPIPE_TARGET", "models/deployable.json"))


def _structural_pass(label: str, name: str) -> Callable[[], bool]:
    """Build one binding: it holds because its legs do, which the graph already enforces."""

    def strategy() -> bool:
        return True

    strategy.__name__ = name
    strategy.__qualname__ = name
    strategy.__doc__ = f"[structural] {label}"
    return strategy


def _bind_all() -> int:
    """Bind every combining strategy of the target model into this module's namespace."""
    elements = graph.combining_strategies(graph.load(TARGET))
    for element in elements:
        # A distinct function object per node: @jpipe_link appends to a list on the function,
        # so a shared object would collect every id and bind them all to one name.
        name = "structural_" + re.sub(r"[^0-9a-z]+", "_", element["id"].lower())
        globals()[name] = jpipe_link(element["id"])(_structural_pass(element["label"], name))
    return len(elements)


BOUND: int = _bind_all()
