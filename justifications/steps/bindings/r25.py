"""R25 - the pipeline treats the committed CSVs as fixed inputs.

Three legs, because there are three ways a "fixed input" stops being one. It could be read from
somewhere else - so the loader's paths are confronted with the committed splits. The generator
could be invoked from inside a run - so the pipeline source is scanned for it. Or a run could
rewrite the files it read - so the CSV digests are compared across a run.

The third leg is the only one that must actually run the pipeline, and it is the only one that
could catch a write.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo

#: The generator module a run must never reach for.
GENERATOR_MODULE: str = "generate"


@strategy("r25:s_paths", consumes=["dataset_loader"])
def r25_s_paths(dataset_loader) -> Outcome:
    """[check] Confront the loader's read paths with the committed data/ splits."""
    resolved = {
        dataset_loader._REPO_ROOT / "data" / tier / f"{split}.csv"
        for tier in repo.TIERS
        for split in repo.SPLITS
    }
    committed = {repo.split_path(tier, split) for tier in repo.TIERS for split in repo.SPLITS}
    if resolved != committed:
        return Fail(f"the loader reads {sorted(map(str, resolved - committed))}")
    if not all(path.exists() for path in resolved):
        return Fail("the loader resolves a split that is not committed")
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
