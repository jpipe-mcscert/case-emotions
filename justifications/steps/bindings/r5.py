"""R5 - categorical fields stay within their allowed values.

The same two routes as R4, for a different violation: a value outside its allowed set is either
already committed, or the loader lets one in.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo, schema

#: A value in none of the allowed sets, used to perturb one categorical column at a time.
OUT_OF_RANGE: str = "not_a_permitted_value"


@jpipe_link("r5:s_member")
@jpipe(consume=["committed_splits"])
def r5_s_member(committed_splits) -> bool:
    """[check] Test each categorical column's values for membership in its SPECS 2.2 set."""
    return all(
        set(frame[column].unique()) <= allowed
        for frame in committed_splits.values()
        for column, allowed in schema.CATEGORICAL_RANGES.items()
    )


@jpipe_link("r5:s_admit")
@jpipe(consume=["dataset_loader"])
def r5_s_admit(dataset_loader) -> bool:
    """[check] Present the loader an out-of-range categorical value and observe admission."""
    return not any(
        repo.loader_admits(dataset_loader, {**schema.VALID_RECORD, column: OUT_OF_RANGE})
        for column in schema.CATEGORICAL_RANGES
    )
