"""R15 - error severity is the Plutchik wheel distance.

Severity is read two ways in this pipeline - the distance function scores predictions, the cost
matrix prices v3's decision - so both must agree, and each leg checks one against the definition.
A matrix that disagreed with the function would make v3 optimise a severity nobody reports.

SPECS 4.3: with the emotions at positions 0-7, ``d(a, b) = min(|i - j|, 8 - |i - j|)``. The closed
form is restated below rather than imported, so this leg would notice the implementation changing.
"""

from __future__ import annotations

import itertools

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import fixtures

#: The eight emotions in wheel order - position is the whole content of the definition.
WHEEL: tuple[str, ...] = fixtures.EMOTIONS


def _closed_form(a: str, b: str) -> int:
    """SPECS 4.3's definition, written out: the shorter way round an eight-position wheel."""
    i, j = WHEEL.index(a), WHEEL.index(b)
    return min(abs(i - j), len(WHEEL) - abs(i - j))


@strategy("r15:s_cases", consumes=["distance_function"])
def r15_s_cases(distance_function) -> Outcome:
    """[check] Confront distance() with the closed form on self, adjacent and opposite pairs."""
    # Every pair, so the three cases R15 names - self 0, adjacent 1, opposite 4 - are covered
    # along with everything between them.
    for a, b in itertools.product(WHEEL, repeat=2):
        if distance_function(a, b) != _closed_form(a, b):
            return Fail(f"distance({a}, {b}) is {distance_function(a, b)}, not {_closed_form(a, b)}")
    return Pass()


@strategy("r15:s_cells", consumes=["cost_matrix"])
def r15_s_cells(cost_matrix) -> Outcome:
    """[check] Compare each cost-matrix cell with the distance function's value."""
    if cost_matrix.shape != (len(WHEEL), len(WHEEL)):
        return Fail(f"the cost matrix is {cost_matrix.shape}, not 8x8")
    for i, a in enumerate(WHEEL):
        for j, b in enumerate(WHEEL):
            if float(cost_matrix[i][j]) != float(_closed_form(a, b)):
                return Fail(f"cell ({a}, {b}) is {cost_matrix[i][j]}, not {_closed_form(a, b)}")
    return Pass()
