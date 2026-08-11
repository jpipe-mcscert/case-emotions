"""What the step library still owes each model, and where a key has gone wrong.

`UnboundElementValidator` is all-or-nothing: one unbound evidence or strategy and the model does
not run at all. That is fine for a finished model and useless for a half-finished one, so this
report says what is missing *before* a run refuses. Three things are checked, over every model
under `models/`:

* **unbound** - an executable node no ``@jpipe_link`` key names, and which is not a combining
  strategy (those are bound structurally, see ``steps/bindings/structural.py``).
* **ambiguous** - a key naming more than one node. The runner rejects these; the sweep is here so
  a new label collision surfaces at audit time rather than mid-run.
* **incomplete stack** - a requirement citing a shared artifact whose key is missing from that
  fact's ``@jpipe_link`` stack. In a composed model the extra keys are redundant, so the mistake
  hides until someone runs the requirement on its own; this is what catches it. It is also what a
  de-unifying label edit looks like from here.

Run it with `make audit`, from `justifications/`.
"""

from __future__ import annotations

import collections
import importlib
import re
import sys
from pathlib import Path

#: `justifications/` - two levels up from `steps/lib/audit.py`.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `steps.*` imports resolve however this is invoked

from steps.lib import graph  # noqa: E402

MODELS = ROOT / "models"
BINDINGS = ROOT / "steps" / "bindings"
REQUIREMENTS = ROOT / "requirements"

_JUSTIFICATION = re.compile(r"^\s*justification\s+(\S+)\s*\{")
_LEAF = re.compile(r'^\s*(evidence|strategy)\s+(\S+)\s+is\s+"([^"]*)"')


def declared_keys() -> dict[str, list[str]]:
    """Every ``@jpipe_link`` key the hand-written bindings carry, keyed by function name.

    ``structural.py`` is skipped: it binds by reading the target model, so it has no fixed keys
    and is accounted for separately.
    """
    keys: dict[str, list[str]] = {}
    for path in sorted(BINDINGS.glob("*.py")):
        if path.stem == "structural":
            continue
        module = importlib.import_module(f"steps.bindings.{path.stem}")
        for name in dir(module):
            attribute = getattr(module, name)
            for key in getattr(attribute, "__jpipe_link_ids__", None) or []:
                keys.setdefault(f"{path.stem}.{name}", []).append(key)
    return keys


def cited_evidence() -> dict[str, list[str]]:
    """Every evidence label in ``requirements/``, with the ``<justification>:<local id>`` keys that name it."""
    labels: dict[str, list[str]] = collections.defaultdict(list)
    for path in sorted(REQUIREMENTS.glob("r*.jd")):
        justification = None
        for line in path.read_text(encoding="utf-8").splitlines():
            declaration = _JUSTIFICATION.match(line)
            if declaration:
                justification = declaration.group(1)
            leaf = _LEAF.match(line)
            if leaf and justification and leaf.group(1) == "evidence":
                labels[leaf.group(3)].append(f"{justification}:{leaf.group(2)}")
    return dict(labels)


def main(strict: bool = False) -> int:
    """Report each model's unbound nodes and each key's resolution.

    Two tallies, because they mean different things. *Pending* nodes are simply not bound yet -
    the expected state while the library is being written one requirement at a time. *Errors* are
    mistakes: a key naming two nodes, or a shared fact missing one of its citing requirements.
    Exit is non-zero on an error always, and on anything pending under ``--strict`` (the gate for
    a finished corpus).
    """
    by_function = declared_keys()
    every_key = sorted({key for keys in by_function.values() for key in keys})

    errors = 0
    pending = 0
    print(f"{len(every_key)} keys over {len(by_function)} bound functions\n")

    print(f"{'model':30s} {'exec':>5} {'bound':>6} {'struct':>7} {'unbound':>8} {'ambig':>6}")
    for path in sorted(MODELS.glob("*.json")):
        model = graph.load(path)
        nodes = {element["id"] for element in graph.executable(model)}
        structural = {element["id"] for element in graph.combining_strategies(model)}
        bound: set[str] = set()
        ambiguous = []
        for key in every_key:
            hits = graph.resolve(model, key)
            bound |= hits
            if len(hits) > 1:
                ambiguous.append((key, sorted(hits)))
        unbound = nodes - bound - structural
        pending += len(unbound)
        errors += len(ambiguous)
        mark = "done" if not unbound else ""
        print(
            f"{path.stem:30s} {len(nodes):5d} {len(bound & nodes):6d} {len(structural):7d} "
            f"{len(unbound):8d} {len(ambiguous):6d}  {mark}"
        )
        for key, hits in ambiguous:
            print(f"    ERROR ambiguous key {key!r} -> {hits}")

    print("\nshared facts - every citing requirement must appear in the @jpipe_link stack")
    for label, keys in sorted(cited_evidence().items()):
        if len(keys) < 2:
            continue
        owner = next(
            (fn for fn, declared in by_function.items() if set(keys) & set(declared)), None
        )
        if owner is None:
            print(f"  pending          {label}")
            continue
        missing = sorted(set(keys) - set(by_function[owner]))
        if missing:
            errors += len(missing)
            print(f"  ERROR  {owner}: missing {missing}   ({label})")
        else:
            print(f"  ok     {owner}: all {len(keys)} citing requirements   ({label})")

    print(f"\n{pending} node(s) pending, {errors} error(s)")
    return 1 if errors or (strict and pending) else 0


if __name__ == "__main__":
    raise SystemExit(main(strict="--strict" in sys.argv))
