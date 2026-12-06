"""R25 - the pipeline treats the committed CSVs as fixed inputs.

Four legs, because there are four ways a "fixed input" stops being one. It could be read from
somewhere else - so the paths the loader hands its reader are confronted with the committed splits.
It could be read by something other than the loader - so the source is scanned for a second
reader. The generator could be invoked from inside a run - so the source is scanned for it too. Or
a run could rewrite the files it read - so the CSV digests are compared across a smoke run of each
entry point.

The digest leg is the only one that must actually run the pipeline, and the only one that could
catch a write. The references the scans confront the source with live in ``steps/lib/inputs.py``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo
from steps.lib.inputs import CSV_MODULE, CSV_READ_CALLS, GENERATOR_MODULE, LOADER


def _csv_readers(tree: ast.AST) -> list[ast.AST]:
    """Every node of ``tree`` that reaches a CSV reader: a reference to one, an import, or ``csv``."""
    found: list[ast.AST] = []
    for node in ast.walk(tree):
        # Any reference to a reader by name, called or not: `reader = pd.read_csv` is caught where
        # the name is taken, since the later `reader(...)` no longer carries it.
        if isinstance(node, ast.Attribute) and node.attr in CSV_READ_CALLS:
            found.append(node)
        elif isinstance(node, ast.Name) and node.id in CSV_READ_CALLS:
            found.append(node)
        elif isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == CSV_MODULE for alias in node.names):
                found.append(node)
        elif isinstance(node, ast.ImportFrom):
            # An imported reader is flagged where it is imported: under an alias, its calls no
            # longer carry the name.
            if node.level == 0 and (node.module or "").split(".")[0] == CSV_MODULE:
                found.append(node)
            elif any(alias.name in CSV_READ_CALLS for alias in node.names):
                found.append(node)
    return found


def _loader_body(tree: ast.AST) -> set[int]:
    """The ids of every node inside ``Dataset.from_csv``, the reads that are allowed."""
    _, cls, method = LOADER
    return {
        id(inner)
        for outer in ast.walk(tree)
        if isinstance(outer, ast.ClassDef) and outer.name == cls
        for function in outer.body
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) and function.name == method
        for inner in ast.walk(function)
    }


class _Pandas:
    """pandas, as one loader copy sees it: the real module, but with ``read_csv`` replaced."""

    def __init__(self, pandas: ModuleType, read_csv: Callable[..., Any]) -> None:
        """Hold pandas and the replacement reader."""
        self._pandas = pandas
        self.read_csv = read_csv

    def __getattr__(self, name: str) -> Any:
        """Everything else is pandas' own."""
        return getattr(self._pandas, name)


@strategy("r25:s_paths", consumes=["dataset_loader", "committed_splits"])
def r25_s_paths(dataset_loader, committed_splits: dict) -> Outcome:
    """[check] Confront the loader's read paths with the committed data/ splits."""
    # Ask load_split for every split, with pandas' reader replaced by one that records the path it
    # is handed and returns the committed frame: what is confronted is the path the reader gets at
    # the end of load_split and from_csv, not one rebuilt from the loader's root. A loader that read
    # through another function records nothing, and fails below. The reader is replaced in a private
    # copy of the loader only: pandas itself, and the loader other steps use, stay untouched.
    loader = repo.private_copy(dataset_loader)
    pandas = loader.pd
    handed: dict[tuple[str, str], list[str]] = {}
    for key in sorted(committed_splits):
        calls = handed.setdefault(key, [])

        def reader(path, *_args, _frame=committed_splits[key], _calls=calls, **_kwargs):
            _calls.append(str(path))
            return _frame.copy()

        loader.pd = _Pandas(pandas, reader)
        try:
            loader.load_split(*key)
        except (OSError, ValueError) as error:
            return Fail(f"the loader refuses the committed {key}: {error}")
    stray = {
        key: paths
        for key, paths in handed.items()
        if [Path(path).resolve() for path in paths] != [repo.split_path(*key).resolve()]
    }
    if stray:
        return Fail(f"the loader reads outside the committed splits: {stray}")
    return Pass()


@strategy("r25:s_scan", consumes=["pipeline_source", "entry_points"])
def r25_s_scan(pipeline_source: dict, entry_points: dict) -> Outcome:
    """[check] Scan pipeline source imports for the data generator module."""
    for name, source in {**pipeline_source, **entry_points}.items():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                reached = any(a.name.split(".")[-1] == GENERATOR_MODULE for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                reached = (
                    bool(node.module) and node.module.split(".")[-1] == GENERATOR_MODULE
                ) or any(a.name == GENERATOR_MODULE for a in node.names)
            else:
                continue
            if reached:
                return Fail(f"{name} imports the generator")
    return Pass()


@strategy("r25:s_readers", consumes=["pipeline_source", "entry_points"])
def r25_s_readers(pipeline_source: dict, entry_points: dict) -> Outcome:
    """[check] Scan pipeline source for CSV readers outside the dataset loader."""
    if LOADER[0] not in pipeline_source:
        return Fail(f"no {LOADER[0]} among the pipeline sources")
    stray: list[str] = []
    # Keyed apart, so an entry point that happened to share the loader's file name gets no pass.
    sources = [(name, text, True) for name, text in pipeline_source.items()]
    sources += [(name, text, False) for name, text in entry_points.items()]
    for name, source, in_package in sources:
        tree = ast.parse(source)
        allowed = _loader_body(tree) if in_package and name == LOADER[0] else set()
        stray += [f"{name}:{node.lineno}" for node in _csv_readers(tree) if id(node) not in allowed]
    if stray:
        return Fail(f"a CSV is read outside {'.'.join(LOADER[1:])}: {stray}")
    return Pass()


@strategy("r25:s_digest", consumes=["csv_digests"])
def r25_s_digest(csv_digests: dict) -> Outcome:
    """[check] Compare the committed CSV digests across a run of each entry point."""
    before, runs = csv_digests["before"], csv_digests["after"]
    if not before:
        return Fail("no committed CSV to digest")
    if not runs:
        return Fail("no entry point was run")
    for entry_point, after in runs.items():
        changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
        if changed:
            return Fail(f"a run of {entry_point} changed {changed}")
    return Pass()
