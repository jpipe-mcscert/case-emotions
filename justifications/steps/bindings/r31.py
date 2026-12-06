"""R31 - the source is self-documenting.

A docstring says what a definition is for and an annotation says what it takes and returns; one
without the other leaves half the contract implicit, so the two legs are checked separately.
Scope is `src/` - the shared mechanisms - which is what R31 names.
"""

from __future__ import annotations

import ast

from jpipe_runner import Fail, Outcome, Pass, strategy

#: Node types that must carry a docstring: the module itself, plus every class and function.
_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _is_private(node: ast.AST) -> bool:
    """Dunder methods carry their contract from the data model, so they are out of scope."""
    name = getattr(node, "name", "")
    return name.startswith("__") and name.endswith("__")


@strategy("r31:s_doc", consumes=["pipeline_source"])
def r31_s_doc(pipeline_source: dict) -> Outcome:
    """[check] Walk src/ for a docstring on each module, class and function."""
    if not pipeline_source:
        return Fail("no pipeline source to read")
    for name, source in sorted(pipeline_source.items()):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, _DOCUMENTED) and not _is_private(node):
                if not ast.get_docstring(node):
                    where = getattr(node, "name", "the module")
                    return Fail(f"{name}: {where} has no docstring")
    return Pass()


@strategy("r31:s_types", consumes=["pipeline_source"])
def r31_s_types(pipeline_source: dict) -> Outcome:
    """[check] Walk src/ for annotations on each function's parameters and return."""
    if not pipeline_source:
        return Fail("no pipeline source to read")
    for name, source in sorted(pipeline_source.items()):
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, _FUNCTIONS) or _is_private(node):
                continue
            if node.returns is None:
                return Fail(f"{name}: {node.name} has no return annotation")
            arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            # `self`/`cls` take their type from the class they are defined in.
            if any(a.annotation is None for a in arguments if a.arg not in ("self", "cls")):
                return Fail(f"{name}: {node.name} has an unannotated parameter")
    return Pass()
