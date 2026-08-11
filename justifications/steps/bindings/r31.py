"""R31 - the source is self-documenting.

A docstring says what a definition is for and an annotation says what it takes and returns; one
without the other leaves half the contract implicit, so the two legs are checked separately.
Scope is `src/` - the shared mechanisms - which is what R31 names.
"""

from __future__ import annotations

import ast

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

#: Node types that must carry a docstring: the module itself, plus every class and function.
_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _is_private(node: ast.AST) -> bool:
    """Dunder methods carry their contract from the data model, so they are out of scope."""
    name = getattr(node, "name", "")
    return name.startswith("__") and name.endswith("__")


@jpipe_link("r31:s_doc")
@jpipe(consume=["pipeline_source"])
def r31_s_doc(pipeline_source) -> bool:
    """[check] Walk src/ for a docstring on each module, class and function."""
    for source in pipeline_source.values():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, _DOCUMENTED) and not _is_private(node):
                if not ast.get_docstring(node):
                    return False
    return bool(pipeline_source)


@jpipe_link("r31:s_types")
@jpipe(consume=["pipeline_source"])
def r31_s_types(pipeline_source) -> bool:
    """[check] Walk src/ for annotations on each function's parameters and return."""
    for source in pipeline_source.values():
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, _FUNCTIONS) or _is_private(node):
                continue
            if node.returns is None:
                return False
            arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            # `self`/`cls` take their type from the class they are defined in.
            if any(a.annotation is None for a in arguments if a.arg not in ("self", "cls")):
                return False
    return bool(pipeline_source)
