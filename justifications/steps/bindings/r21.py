"""R21 - the splits are disjoint committed inputs.

Disjoint *by underlying message*, not by row: a counterfactual group holds 27 rows of one
message, so comparing rows would call the splits disjoint even where a test message had leaked
into training. The message is the `text` value, which is what a model sees.
"""

from __future__ import annotations

import itertools

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo


@strategy("r21:s", consumes=["committed_splits"])
def r21_s(committed_splits: dict) -> Outcome:
    """[check] Intersect the three splits' message sets pairwise, in each tier."""
    for tier in repo.TIERS:
        messages = {
            split: set(committed_splits[(tier, split)]["text"]) for split in repo.SPLITS
        }
        for (a, left), (b, right) in itertools.combinations(messages.items(), 2):
            shared = left & right
            if shared:
                return Fail(f"{tier}: {len(shared)} messages are in both {a} and {b}")
    return Pass()
