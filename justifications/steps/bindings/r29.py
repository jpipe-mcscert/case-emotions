"""R29 - the three versions share one implementation.

An entry point breaks the claim two ways, and the two have different causes, so there is a leg
each. A *layering* mistake puts a mechanism in the entry point: the tell is an import, because
every ML mechanism has its home in `src/` (ADR-007), so a `run_vN.py` that reaches for
scikit-learn has stopped being configuration. A *copy-paste* mistake puts the same mechanism in
two siblings: the tell is a computation appearing in more than one of them.

Delegation is not duplication. The three entry points call the same mechanisms in the same order
- that parallel wiring is the shared implementation showing through, and is exactly what R29
wants. What must not repeat is computation the entry point does itself.
"""

from __future__ import annotations

import ast
import itertools

from jpipe_runner import Fail, Outcome, Pass, strategy

#: All an entry point may import: its argument parsing, its logging, and the shared package.
ALLOWED_IMPORTS: frozenset[str] = frozenset({"__future__", "argparse", "logging", "src"})

#: The only definition an entry point may carry - the `main` that wires its stages together.
ALLOWED_DEFINITIONS: frozenset[str] = frozenset({"main"})

#: Nodes that make a statement a *computation* rather than a delegation. A call is delegation;
#: an operator, a comprehension or a branch is the entry point doing work of its own.
_COMPUTATION = (
    ast.BinOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.For, ast.While, ast.If,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda,
)


def _imports(source: str) -> set[str]:
    """The top-level packages a source file imports."""
    packages: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            packages.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            packages.add(node.module.split(".")[0])
    return packages


def _definitions(source: str) -> set[str]:
    """The classes and functions a source file defines at module level."""
    return {
        node.name
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _computations(source: str) -> set[str]:
    """Every statement in which the entry point computes rather than delegates.

    The ``if __name__ == "__main__"`` guard is excluded: it is the module protocol, identical
    everywhere by convention, and repeating it is not a duplicated mechanism.
    """
    tree = ast.parse(source)
    body = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in ALLOWED_DEFINITIONS
    ]
    return {
        ast.unparse(statement)
        for function in body
        for statement in ast.walk(function)
        if isinstance(statement, ast.stmt)
        and any(isinstance(inner, _COMPUTATION) for inner in ast.walk(statement))
    }


@strategy("r29:s_read", consumes=["entry_points", "pipeline_source"])
def r29_s_read(entry_points: dict, pipeline_source: dict) -> Outcome:
    """[check] Confront each entry point's content with the mechanisms src/ provides."""
    if not entry_points:
        return Fail("no entry point to read")
    provided: set[str] = set()
    for source in pipeline_source.values():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                provided.add(node.name)
    for name, source in sorted(entry_points.items()):
        outside = _imports(source) - ALLOWED_IMPORTS
        if outside:
            return Fail(f"{name} reaches for {sorted(outside)}, outside src/")
        own = _definitions(source) - ALLOWED_DEFINITIONS
        if own:
            return Fail(f"{name} defines {sorted(own)} of its own")
        if not _called_into(source, provided):
            return Fail(f"{name} calls nothing src/ provides, so it is not merely wiring")
    return Pass()


def _called_into(source: str, provided: set[str]) -> bool:
    """Whether the source calls at least one of the mechanisms ``src/`` exposes."""
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Attribute, ast.Name))
    }
    return bool(called & provided)


@strategy("r29:s_siblings", consumes=["entry_points"])
def r29_s_siblings(entry_points: dict) -> Outcome:
    """[check] Compare the three entry points with each other for repeated logic."""
    computed = {name: _computations(source) for name, source in entry_points.items()}
    for (a, left), (b, right) in itertools.combinations(sorted(computed.items()), 2):
        shared = left & right
        if shared:
            return Fail(f"{a} and {b} both compute {sorted(shared)[0]!r}")
    return Pass()
