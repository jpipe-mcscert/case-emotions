"""R25 - the pipeline treats the committed CSVs as fixed inputs.

Four legs, because there are four ways a "fixed input" stops being one. It could be read from
somewhere else - so the paths the loader hands its reader are confronted with the committed splits.
It could be read by something other than the loader - so the source is scanned for a second reader. The generator
could be invoked from inside a run - so the pipeline source is scanned for it. Or a run could
rewrite the files it read - so the CSV digests are compared across a smoke run of each entry point.

The third leg is the only one that must actually run the pipeline, and it is the only one that
could catch a write.
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo

#: The generator module a run must never reach for.
GENERATOR_MODULE: str = "generate"

#: Calls that read a CSV, by the name they are called through: pandas and polars ``read_csv`` and
#: ``read_table``, numpy ``loadtxt`` and ``genfromtxt``.
CSV_READ_CALLS: frozenset[str] = frozenset({"read_csv", "read_table", "loadtxt", "genfromtxt"})

#: The standard-library module whose readers parse CSV.
CSV_MODULE: str = "csv"

#: The one place a CSV may be read: ``Dataset.from_csv`` in ``src/data.py``.
LOADER: tuple[str, str, str] = ("data.py", "Dataset", "from_csv")


def _csv_readers(tree: ast.AST) -> list[ast.AST]:
    """Every node of ``tree`` that reads a CSV: a CSV-reading call, or an import of ``csv``."""
    found: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in CSV_READ_CALLS:
                found.append(node)
        elif isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == CSV_MODULE for alias in node.names):
                found.append(node)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and (node.module or "").split(".")[0] == CSV_MODULE:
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


@strategy("r25:s_paths", consumes=["dataset_loader", "committed_splits"])
def r25_s_paths(dataset_loader, committed_splits: dict) -> Outcome:
    """[check] Confront the loader's read paths with the committed data/ splits."""
    # Ask load_split for every split, with the reader replaced by one that records the path it is
    # handed: what is confronted is the path a run reads, not one rebuilt from the loader's root.
    handed: list[Path] = []
    with patch.object(dataset_loader.Dataset, "from_csv", staticmethod(handed.append)):
        for tier, split in sorted(committed_splits):
            dataset_loader.load_split(tier, split)
    expected = [repo.split_path(tier, split) for tier, split in sorted(committed_splits)]
    stray = [str(path) for path, want in zip(handed, expected) if Path(path).resolve() != want.resolve()]
    if len(handed) != len(expected) or stray:
        return Fail(f"the loader reads outside the committed splits: {stray or handed}")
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
    before, after = csv_digests["before"], csv_digests["after"]
    if not before:
        return Fail("no committed CSV to digest")
    changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
    if changed:
        return Fail(f"a run changed {changed}")
    return Pass()
