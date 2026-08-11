"""R25 - the pipeline treats the committed CSVs as fixed inputs.

Three legs, because there are three ways a "fixed input" stops being one. It could be read from
somewhere else - so the loader's paths are confronted with the committed splits. The generator
could be invoked from inside a run - so the pipeline source is scanned for it. Or a run could
rewrite the files it read - so the CSV digests are compared across a run.

The third leg is the only one that must actually run the pipeline, and it is the only one that
could catch a write.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo

#: The generator module a run must never reach for.
GENERATOR_MODULE: str = "generate"


@jpipe_link("r25:s_paths")
@jpipe(consume=["dataset_loader"])
def r25_s_paths(dataset_loader) -> bool:
    """[check] Confront the loader's read paths with the committed data/ splits."""
    resolved = {
        dataset_loader._REPO_ROOT / "data" / tier / f"{split}.csv"
        for tier in repo.TIERS
        for split in repo.SPLITS
    }
    committed = {repo.split_path(tier, split) for tier in repo.TIERS for split in repo.SPLITS}
    return resolved == committed and all(path.exists() for path in resolved)


@jpipe_link("r25:s_scan")
@jpipe(consume=["pipeline_source", "entry_points"])
def r25_s_scan(pipeline_source, entry_points) -> bool:
    """[check] Scan pipeline source imports for the data generator module."""
    import ast

    for source in {**pipeline_source, **entry_points}.values():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                if any(a.name.split(".")[-1] == GENERATOR_MODULE for a in node.names):
                    return False
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[-1] == GENERATOR_MODULE:
                    return False
                if any(a.name == GENERATOR_MODULE for a in node.names):
                    return False
    return True


@jpipe_link("r25:s_digest")
@jpipe(consume=["csv_digests"])
def r25_s_digest(csv_digests) -> bool:
    """[check] Compare the committed CSV digests across a run of each entry point."""
    return bool(csv_digests["before"]) and csv_digests["before"] == csv_digests["after"]
