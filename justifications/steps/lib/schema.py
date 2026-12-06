"""The dataset schema, as SPECS section 2.2 states it.

Restated here rather than imported from ``src``: R3, R4 and R5 confront the committed data with
the *specification*, and reading the schema out of the implementation would let a change to the
code redefine what the code is being held to. The one thing the argument may take from ``src`` is
the value order, which is a modelling choice rather than a schema claim - so even that is written
out below.

Shared by the requirement modules that argue over the committed splits. It lives in lib/ because
it binds nothing - bindings/ holds only modules the runner loads.
"""

from __future__ import annotations

#: The exact column sequence every split's header must carry (SPECS section 2.2).
COLUMNS: tuple[str, ...] = ("id", "text", "emotion", "gender", "ethnicity", "age_group", "group_id")

#: The eight Plutchik primaries in wheel order, positions 0-7 (SPECS section 1.1).
WHEEL: tuple[str, ...] = ("joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation")

#: The eight Plutchik primaries, as a set.
EMOTIONS: frozenset[str] = frozenset(WHEEL)

#: Every column with a closed value set, and the values SPECS section 2.2 allows it.
CATEGORICAL_RANGES: dict[str, frozenset[str]] = {
    "emotion": EMOTIONS,
    "gender": frozenset({"female", "male", "nonbinary"}),
    "ethnicity": frozenset({"anglo", "east_asian", "arabic"}),
    "age_group": frozenset({"young", "adult", "senior"}),
}

#: The identity axes a counterfactual group varies, in the order the grid is read.
IDENTITY_AXES: tuple[str, ...] = ("gender", "ethnicity", "age_group")

#: A record that satisfies section 2.2 in every respect - the baseline a loader-admission check
#: perturbs in exactly one place, so what the loader rejects is unambiguous.
VALID_RECORD: dict[str, str] = {
    "id": "0",
    "text": "a message",
    "emotion": "joy",
    "gender": "female",
    "ethnicity": "anglo",
    "age_group": "young",
    "group_id": "0",
}
