"""R4 - every record is complete.

Two routes an empty cell could take to training, and a leg each: it is already in the committed
data, or the loader admits one. Neither subsumes the other - clean data says nothing about what
the loader would accept, and a strict loader says nothing about what is committed.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo, schema


@jpipe_link("r4:s_scan")
@jpipe(consume=["committed_splits"])
def r4_s_scan(committed_splits) -> bool:
    """[check] Scan every cell of the committed splits for a missing or empty value."""
    for frame in committed_splits.values():
        if frame.isna().to_numpy().any():
            return False
        if frame.map(lambda cell: str(cell).strip() == "").to_numpy().any():
            return False
    return True


@jpipe_link("r4:s_admit")
@jpipe(consume=["dataset_loader"])
def r4_s_admit(dataset_loader) -> bool:
    """[check] Present the loader a record with an empty cell and observe admission."""
    return not any(
        repo.loader_admits(dataset_loader, {**schema.VALID_RECORD, column: ""})
        for column in schema.COLUMNS
    )
