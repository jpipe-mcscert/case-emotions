"""Deployable bindings - the Utility branch (GOALS.md G4): accuracy/macro-F1 (R17) and well-formed
output (R1/R2). R17 is shared with FATES transparency, so its accuracy strategy lives in ``shared.py``
(`a_unified_13`); this branch consumes it and binds the R1/R2 prediction-shape nodes.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # steps/ (for _common)

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import check_one_label, check_valid_labels

JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:utility:r1:e_one")
@jpipe(produce=["a_utility_r1_e_one"])
def utility_r1_e_one(produce: JpipeProduce) -> bool:
    """[evidence] R1 - the classifier returns exactly one label per input row."""
    if check_one_label():
        produce("a_utility_r1_e_one", True)
        return True
    return False


@jpipe_link("deployable:utility:r1:e_valid")
@jpipe(produce=["a_utility_r1_e_valid"])
def utility_r1_e_valid(produce: JpipeProduce) -> bool:
    """[evidence] R2 - every predicted label is one of the eight Plutchik primaries."""
    if check_valid_labels():
        produce("a_utility_r1_e_valid", True)
        return True
    return False


@jpipe_link("deployable:utility:r1:s")
@jpipe(consume=["a_utility_r1_e_one", "a_utility_r1_e_valid"], produce=[])
def utility_r1_s(a_utility_r1_e_one: bool, a_utility_r1_e_valid: bool, produce: JpipeProduce) -> bool:
    """[strategy] R1/R2 - one label per row (R1), each a Plutchik primary (R2)."""
    return all([a_utility_r1_e_one, a_utility_r1_e_valid])


@jpipe_link("deployable:utility:r1:c")
@jpipe(produce=["a_utility_r1_c"], consume=[])
def utility_r1_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R1 - exactly one Plutchik emotion is assigned per record."""
    produce("a_utility_r1_c", True)
    return True


@jpipe_link("deployable:utility:assembleStrategy")
@jpipe(consume=["a_unified_13", "a_utility_r1_c"], produce=[])
def utility_assembleStrategy(a_unified_13: bool, a_utility_r1_c: bool, produce: JpipeProduce) -> bool:
    """[strategy] G4 - accurate (R17, shared) and well-formed predictions (R1/R2)."""
    return all([a_unified_13, a_utility_r1_c])


@jpipe_link("deployable:utility:assembleConclusion")
@jpipe(produce=["a_utility_assembleConclusion"], consume=[])
def utility_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G4 - the classifier is useful."""
    produce("a_utility_assembleConclusion", True)
    return True
