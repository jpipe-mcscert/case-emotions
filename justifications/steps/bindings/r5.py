"""R5 - categorical fields stay within their allowed values.

The same two routes as R4, for a different violation: a value outside its allowed set is either
already committed, or the loader lets one in.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo, schema

#: A value in none of the allowed sets, used to perturb one categorical column at a time.
OUT_OF_RANGE: str = "not_a_permitted_value"


@strategy("r5:s_member", consumes=["committed_splits"])
def r5_s_member(committed_splits: dict) -> Outcome:
    """[check] Test each categorical column's values for membership in its SPECS 2.2 set."""
    for (tier, split), frame in committed_splits.items():
        for column, allowed in schema.CATEGORICAL_RANGES.items():
            outside = set(frame[column].unique()) - allowed
            if outside:
                return Fail(f"{tier}/{split} {column} holds {sorted(outside)}")
    return Pass()


@strategy("r5:s_admit", consumes=["dataset_loader"])
def r5_s_admit(dataset_loader) -> Outcome:
    """[check] Present the loader an out-of-range categorical value and observe admission."""
    admitted = [
        column
        for column in schema.CATEGORICAL_RANGES
        if repo.loader_admits(dataset_loader, {**schema.VALID_RECORD, column: OUT_OF_RANGE})
    ]
    if admitted:
        return Fail(f"the loader admits an out-of-range value in {admitted}")
    return Pass()
