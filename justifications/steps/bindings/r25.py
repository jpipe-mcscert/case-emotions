"""R25 - the pipeline treats the committed CSVs as fixed inputs.

Three legs, because there are three ways a "fixed input" stops being one. It could be read from
somewhere else - so the paths the loader hands its reader are confronted with the committed splits. The generator
could be invoked from inside a run - so the pipeline source is scanned for it. Or a run could
rewrite the files it read - so the CSV digests are compared across a smoke run of each entry point.

The third leg is the only one that must actually run the pipeline, and it is the only one that
could catch a write.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo

#: The generator module a run must never reach for.
GENERATOR_MODULE: str = "generate"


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
    import ast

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
