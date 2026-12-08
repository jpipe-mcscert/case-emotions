"""The strategies that combine verdicts rather than judge facts.

A requirement's argument is `fact -> check -> verdict`, and above the verdicts sits one more
strategy: r13's `s` stands over `sc_gone` and `sc_text`, not over evidence. Every `assemble`
adds another. Those strategies make no check of their own - they hold exactly when their legs
hold - and the runner already enforces that: a failed leg FAILs, its verdict SKIPs, and the
strategy above SKIPs before its code is ever called. So any `all([...])` written here would be
unreachable on failure and trivially true otherwise.

They still have to be *bound* - jpipe-runner refuses a strategy without a step (V04E) - so they
are bound here, structurally, in one loop over every compiled model in `models/`. Reading the
models rather than listing nodes means this file covers each goal's own `assemble` nodes with no
per-model code: 47 nodes in `deployable`, one in `efficiency`, and the right ones in between.

Every model, not the one under way: jpipe-runner does not tell a library which model it runs,
and a step whose id names no node of that model is left out. So `make run-<model>` and a run
from the editor bind the same steps. Each node is bound once, under the id it had in the model
that created it: `r29:s` binds `deployable:unified_1` too, which has it among its origins, and
`maintainability:assembleStrategy` binds the `maintainability` model, which no file compiles on
its own (`graph.covering_strategies`). The models are the Makefile's compiled copies: after
adding a combining strategy to a `.jd`, rebuild them (`make`) before running it from elsewhere.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from jpipe_runner import Outcome, Pass, strategy

from steps.lib import graph

#: The compiled models, found from this file rather than from the folder the run starts in.
MODELS: Path = Path(__file__).resolve().parents[2] / "models"


def _structural_pass(label: str, name: str) -> Callable[[], Outcome]:
    """Build one step: it holds because its legs do, which the runner already enforces."""

    def combine() -> Outcome:
        return Pass()

    combine.__name__ = name
    combine.__qualname__ = name
    combine.__doc__ = f"[structural] {label}"
    return combine


def _bind_all() -> int:
    """Bind every combining strategy of every compiled model into this module's namespace."""
    elements = graph.covering_strategies([graph.load(model) for model in sorted(MODELS.glob("*.json"))])
    for element in elements:
        # A distinct function per node: one function is one step, and implements one element.
        name = "structural_" + re.sub(r"[^0-9a-z]+", "_", element["id"].lower())
        globals()[name] = strategy(element["id"])(_structural_pass(element["label"], name))
    return len(elements)


BOUND: int = _bind_all()
