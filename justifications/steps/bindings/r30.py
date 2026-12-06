"""R30 - runs are deterministic.

Two legs, because neither subsumes the other: an inspection cannot see a nondeterministic fit,
and two agreeing runs cannot show *why* they agree. So one leg reads every stochastic component
in the source for the project seed, and the other runs each entry point twice and compares
the predictions the two runs wrote.

The retraining leg runs on the smoke tier. Determinism is a property of the seeded code path, not
of the data volume, and the same components are exercised either way.
"""

from __future__ import annotations

import ast

from jpipe_runner import Fail, Outcome, Pass, strategy

#: The project seed (src/__init__.py), and the keyword through which a component receives it.
SEED_NAME: str = "RANDOM_STATE"
SEED_KEYWORD: str = "random_state"


def _carries_the_seed(source: str) -> set[str]:
    """Every name that holds the project seed in this source.

    The seed rarely reaches a component directly: it is a parameter's default, stored on the
    instance, and handed on from there. So the names are followed - ``RANDOM_STATE`` itself, any
    parameter defaulting to it, and any attribute assigned from one of those.
    """
    carriers = {SEED_NAME}
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            defaults = [None] * (len(arguments) - len(node.args.defaults)) + list(node.args.defaults)
            for argument, default in zip(arguments, defaults):
                if isinstance(default, ast.Name) and default.id in carriers:
                    carriers.add(argument.arg)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            if node.value.id in carriers:
                for target in node.targets:
                    if isinstance(target, ast.Attribute):
                        carriers.add(target.attr)
                    elif isinstance(target, ast.Name):
                        carriers.add(target.id)
    return carriers


@strategy("r30:s_inspect", consumes=["pipeline_source", "entry_points"])
def r30_s_inspect(pipeline_source: dict, entry_points: dict) -> Outcome:
    """[check] Confront each stochastic component in the source with the project seed."""
    seeded = 0
    for name, source in {**pipeline_source, **entry_points}.items():
        carriers = _carries_the_seed(source)
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if keyword.arg != SEED_KEYWORD:
                    continue
                value = keyword.value
                held = value.id if isinstance(value, ast.Name) else getattr(value, "attr", None)
                # A literal seed, a None, or a name that never touched RANDOM_STATE all mean the
                # component is seeded from somewhere other than the project seed.
                if held not in carriers:
                    return Fail(f"{name}:{node.lineno} seeds a component from {ast.unparse(value)}")
                seeded += 1
    # At least one component must be seeded: a pipeline that seeds nothing would pass vacuously.
    if not seeded:
        return Fail("no component is seeded at all")
    return Pass()


@strategy("r30:s_compare", consumes=["repeated_runs"])
def r30_s_compare(repeated_runs: dict) -> Outcome:
    """[check] Compare the predictions of each entry point's two smoke runs."""
    if not repeated_runs:
        return Fail("no run to compare")
    for entry_point, (first, second) in sorted(repeated_runs.items()):
        if not first:
            return Fail(f"the runs of {entry_point} predicted nothing")
        if len(first) != len(second):
            return Fail(f"two runs of {entry_point} predicted {len(first)} and {len(second)} labels")
        if first != second:
            differing = sum(a != b for a, b in zip(first, second))
            return Fail(f"two runs of {entry_point} disagree on {differing} predictions")
    return Pass()
