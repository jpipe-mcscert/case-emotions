"""R4 - every record is complete.

Two routes an empty cell could take to training, and a leg each: it is already in the committed
data, or the loader admits one. Neither subsumes the other - clean data says nothing about what
the loader would accept, and a strict loader says nothing about what is committed.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo, schema


@strategy("r4:s_scan", consumes=["committed_splits"])
def r4_s_scan(committed_splits: dict) -> Outcome:
    """[check] Scan every cell of the committed splits for a missing or empty value."""
    for (tier, split), frame in committed_splits.items():
        if frame.isna().to_numpy().any():
            return Fail(f"{tier}/{split} has a missing value")
        if frame.map(lambda cell: str(cell).strip() == "").to_numpy().any():
            return Fail(f"{tier}/{split} has an empty cell")
    return Pass()


@strategy("r4:s_admit", consumes=["dataset_loader"])
def r4_s_admit(dataset_loader) -> Outcome:
    """[check] Present the loader a record with an empty cell and observe admission."""
    admitted = [
        column
        for column in schema.COLUMNS
        if repo.loader_admits(dataset_loader, {**schema.VALID_RECORD, column: ""})
    ]
    if admitted:
        return Fail(f"the loader admits a record with an empty {admitted}")
    return Pass()
