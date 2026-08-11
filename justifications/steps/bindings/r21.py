"""R21 - the splits are disjoint committed inputs.

Disjoint *by underlying message*, not by row: a counterfactual group holds 27 rows of one
message, so comparing rows would call the splits disjoint even where a test message had leaked
into training. The message is the `text` value, which is what a model sees.
"""

from __future__ import annotations

import itertools

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo


@jpipe_link("r21:s")
@jpipe(consume=["committed_splits"])
def r21_s(committed_splits) -> bool:
    """[check] Intersect the three splits' message sets pairwise, in each tier."""
    for tier in repo.TIERS:
        messages = {
            split: set(committed_splits[(tier, split)]["text"]) for split in repo.SPLITS
        }
        if any(a & b for a, b in itertools.combinations(messages.values(), 2)):
            return False
    return True
