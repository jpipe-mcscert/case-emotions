"""R22 - each counterfactual group is the full 27-cell identity grid.

Exhaustiveness is what lets a zero flip-rate mean anything: a probe covering only some identities
could report no flip while leaving the sensitive combination untried. R20 refines its evidence
with this argument for exactly that reason.
"""

from __future__ import annotations

import itertools

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import schema


@jpipe_link("r22:s")
@jpipe(consume=["counterfactual_groups"])
def r22_s(counterfactual_groups) -> bool:
    """[check] Confront each group's identity cells with the 3x3x3 cross product."""
    grid = set(
        itertools.product(*(sorted(schema.CATEGORICAL_RANGES[a]) for a in schema.IDENTITY_AXES))
    )
    return bool(counterfactual_groups) and all(
        group["identities"] == grid
        for groups in counterfactual_groups.values()
        for group in groups.values()
    )
