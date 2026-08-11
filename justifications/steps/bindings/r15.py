"""R15 - error severity is the Plutchik wheel distance.

Severity is read two ways in this pipeline - the distance function scores predictions, the cost
matrix prices v3's decision - so both must agree, and each leg checks one against the definition.
A matrix that disagreed with the function would make v3 optimise a severity nobody reports.

SPECS 4.3: with the emotions at positions 0-7, ``d(a, b) = min(|i - j|, 8 - |i - j|)``. The closed
form is restated below rather than imported, so this leg would notice the implementation changing.
"""

from __future__ import annotations

import itertools

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import fixtures

#: The eight emotions in wheel order - position is the whole content of the definition.
WHEEL: tuple[str, ...] = fixtures.EMOTIONS


def _closed_form(a: str, b: str) -> int:
    """SPECS 4.3's definition, written out: the shorter way round an eight-position wheel."""
    i, j = WHEEL.index(a), WHEEL.index(b)
    return min(abs(i - j), len(WHEEL) - abs(i - j))


@jpipe_link("r15:s_cases")
@jpipe(consume=["distance_function"])
def r15_s_cases(distance_function) -> bool:
    """[check] Confront distance() with the closed form on self, adjacent and opposite pairs."""
    # Every pair, so the three cases R15 names - self 0, adjacent 1, opposite 4 - are covered
    # along with everything between them.
    return all(
        distance_function(a, b) == _closed_form(a, b)
        for a, b in itertools.product(WHEEL, repeat=2)
    )


@jpipe_link("r15:s_cells")
@jpipe(consume=["cost_matrix"])
def r15_s_cells(cost_matrix) -> bool:
    """[check] Compare each cost-matrix cell with the distance function's value."""
    if cost_matrix.shape != (len(WHEEL), len(WHEEL)):
        return False
    return all(
        float(cost_matrix[i][j]) == float(_closed_form(a, b))
        for i, a in enumerate(WHEEL)
        for j, b in enumerate(WHEEL)
    )
