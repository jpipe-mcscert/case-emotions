"""R26 - the rich tier has the specified balanced volume.

Volume and balance fail independently: a split can hit its row count while over-representing one
emotion, and be perfectly even at the wrong size. Both are read off the same committed splits, so
the fact is named once and each check says which property of it it reads.

The tolerance is real. SPECS 9.4 states the volumes as approximate (`~16,000`), because generation
de-duplicates and a few messages are lost per emotion; what must hold is the specified shape, not
an exact count.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

#: The rich-tier volume table (SPECS section 9.4), and the counterfactual's exact decomposition.
EXPECTED_ROWS: dict[str, int] = {"train": 16_000, "test": 4_000, "counterfactual": 10_800}

#: How far a split may fall short of its specified volume. SPECS states these as `~`.
TOLERANCE: float = 0.10

#: The eight emotions must be evenly represented to within this share of the per-emotion mean.
BALANCE_TOLERANCE: float = 0.10

#: Identity variants per counterfactual group (3 gender x 3 ethnicity x 3 age_group).
VARIANTS_PER_GROUP: int = 27


@strategy("r26:s_rows", consumes=["rich_splits"])
def r26_s_rows(rich_splits: dict) -> Outcome:
    """[check] Count rows per rich split against the SPECS 9.4 volume table."""
    for split, expected in EXPECTED_ROWS.items():
        actual = len(rich_splits[split])
        if abs(actual - expected) > expected * TOLERANCE:
            return Fail(f"{split} has {actual} rows, specified ~{expected}")
    # The counterfactual decomposes as groups x 27, exactly - a partial group would break R22.
    counterfactual = len(rich_splits["counterfactual"])
    if counterfactual % VARIANTS_PER_GROUP:
        return Fail(f"{counterfactual} counterfactual rows are not whole groups of 27")
    return Pass()


@strategy("r26:s_spread", consumes=["rich_splits"])
def r26_s_spread(rich_splits: dict) -> Outcome:
    """[check] Count rows per emotion in train and test, groups per emotion in counterfactual."""
    for split in ("train", "test"):
        counts = rich_splits[split]["emotion"].value_counts()
        if not _even(list(counts)):
            return Fail(f"{split} is unbalanced across emotions: {dict(counts)}")
    # Counterfactual balance is over *groups*, not rows: every group contributes 27 rows, so
    # counting rows would say the same thing 27 times over.
    frame = rich_splits["counterfactual"]
    groups_per_emotion = frame.groupby("emotion")["group_id"].nunique()
    if not _even(list(groups_per_emotion)):
        return Fail(f"counterfactual groups are unbalanced: {dict(groups_per_emotion)}")
    return Pass()


def _even(counts: list[int]) -> bool:
    """Whether eight counts sit within the balance tolerance of their mean."""
    if len(counts) != 8 or not all(counts):
        return False
    mean = sum(counts) / len(counts)
    return all(abs(count - mean) <= mean * BALANCE_TOLERANCE for count in counts)
