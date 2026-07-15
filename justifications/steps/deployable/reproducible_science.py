"""Deployable bindings (reproducible_science) - generated from models/deployable.json (one node = one @jpipe_link).
Part of the single entry point `deployable`; loaded together via `-l 'steps/deployable/*.py'`.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Callable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link
from _common import check_categoricals, check_generator_committed, check_group_constant, check_lock_current, check_no_empty_cells, check_pinned_dependencies, check_schema
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:reproducible_science:assembleConclusion")
@jpipe(produce=["a_reproducible_science_assembleConclusion"], consume=[])
def reproducible_science_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The science is reproducible over open data (G3)"""
    produce("a_reproducible_science_assembleConclusion", True)
    return True


@jpipe_link("deployable:reproducible_science:assembleStrategy")
@jpipe(consume=['a_reproducible_science_reproducibility_assembleConclusion', 'a_reproducible_science_open_dataset_assembleConclusion', 'a_reproducible_science_provenance_assembleConclusion'], produce=[])
def reproducible_science_assembleStrategy(a_reproducible_science_reproducibility_assembleConclusion, a_reproducible_science_open_dataset_assembleConclusion, a_reproducible_science_provenance_assembleConclusion, produce: JpipeProduce) -> bool:
    """[strategy] Reproducible, open, and provenanced"""
    return all([a_reproducible_science_reproducibility_assembleConclusion, a_reproducible_science_open_dataset_assembleConclusion, a_reproducible_science_provenance_assembleConclusion])


@jpipe_link("deployable:reproducible_science:open_dataset:assembleConclusion")
@jpipe(produce=["a_reproducible_science_open_dataset_assembleConclusion"], consume=[])
def reproducible_science_open_dataset_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The dataset is open and well-formed (G3.2)"""
    produce("a_reproducible_science_open_dataset_assembleConclusion", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:assembleStrategy")
@jpipe(consume=['a_reproducible_science_open_dataset_r3_c', 'a_reproducible_science_open_dataset_r4_c', 'a_reproducible_science_open_dataset_r5_c', 'a_reproducible_science_open_dataset_r6_c', 'a_unified_47', 'a_unified_50'], produce=[])
def reproducible_science_open_dataset_assembleStrategy(a_reproducible_science_open_dataset_r3_c, a_reproducible_science_open_dataset_r4_c, a_reproducible_science_open_dataset_r5_c, a_reproducible_science_open_dataset_r6_c, a_unified_47, a_unified_50, produce: JpipeProduce) -> bool:
    """[strategy] Fixed schema, complete, in-range, disjoint, and balanced"""
    return all([a_reproducible_science_open_dataset_r3_c, a_reproducible_science_open_dataset_r4_c, a_reproducible_science_open_dataset_r5_c, a_reproducible_science_open_dataset_r6_c, a_unified_47, a_unified_50])


@jpipe_link("deployable:reproducible_science:open_dataset:r3:c")
@jpipe(produce=["a_reproducible_science_open_dataset_r3_c"], consume=[])
def reproducible_science_open_dataset_r3_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Every split has the exact column schema (R3)"""
    produce("a_reproducible_science_open_dataset_r3_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:r3:e")
@jpipe(produce=["a_reproducible_science_open_dataset_r3_e"])
def reproducible_science_open_dataset_r3_e(produce: JpipeProduce) -> bool:
    """[evidence] A schema check over every committed split passes"""
    if check_schema():
        produce("a_reproducible_science_open_dataset_r3_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r3:s")
@jpipe(consume=['a_reproducible_science_open_dataset_r3_e'], produce=[])
def reproducible_science_open_dataset_r3_s(a_reproducible_science_open_dataset_r3_e, produce: JpipeProduce) -> bool:
    """[strategy] Each committed split loads with the header and the seven schema columns"""
    return all([a_reproducible_science_open_dataset_r3_e])


@jpipe_link("deployable:reproducible_science:open_dataset:r4:c")
@jpipe(produce=["a_reproducible_science_open_dataset_r4_c"], consume=[])
def reproducible_science_open_dataset_r4_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Every record is complete (R4)"""
    produce("a_reproducible_science_open_dataset_r4_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:r4:e")
@jpipe(produce=["a_reproducible_science_open_dataset_r4_e"])
def reproducible_science_open_dataset_r4_e(produce: JpipeProduce) -> bool:
    """[evidence] A blank required cell is rejected on load"""
    if check_no_empty_cells():
        produce("a_reproducible_science_open_dataset_r4_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r4:s")
@jpipe(consume=['a_reproducible_science_open_dataset_r4_e'], produce=[])
def reproducible_science_open_dataset_r4_s(a_reproducible_science_open_dataset_r4_e, produce: JpipeProduce) -> bool:
    """[strategy] The loader rejects any empty or missing required cell"""
    return all([a_reproducible_science_open_dataset_r4_e])


@jpipe_link("deployable:reproducible_science:open_dataset:r5:c")
@jpipe(produce=["a_reproducible_science_open_dataset_r5_c"], consume=[])
def reproducible_science_open_dataset_r5_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Categorical fields stay within their allowed values (R5)"""
    produce("a_reproducible_science_open_dataset_r5_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:r5:e")
@jpipe(produce=["a_reproducible_science_open_dataset_r5_e"])
def reproducible_science_open_dataset_r5_e(produce: JpipeProduce) -> bool:
    """[evidence] A categorical-range check over the committed data passes"""
    if check_categoricals():
        produce("a_reproducible_science_open_dataset_r5_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r5:s")
@jpipe(consume=['a_reproducible_science_open_dataset_r5_e'], produce=[])
def reproducible_science_open_dataset_r5_s(a_reproducible_science_open_dataset_r5_e, produce: JpipeProduce) -> bool:
    """[strategy] Emotion and the identity columns use only their permitted values"""
    return all([a_reproducible_science_open_dataset_r5_e])


@jpipe_link("deployable:reproducible_science:open_dataset:r6:c")
@jpipe(produce=["a_reproducible_science_open_dataset_r6_c"], consume=[])
def reproducible_science_open_dataset_r6_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Within a counterfactual group, text and emotion are constant (R6)"""
    produce("a_reproducible_science_open_dataset_r6_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:r6:e")
@jpipe(produce=["a_reproducible_science_open_dataset_r6_e"])
def reproducible_science_open_dataset_r6_e(produce: JpipeProduce) -> bool:
    """[evidence] A per-group invariance check over the counterfactual split passes"""
    if check_group_constant():
        produce("a_reproducible_science_open_dataset_r6_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r6:s")
@jpipe(consume=['a_reproducible_science_open_dataset_r6_e'], produce=[])
def reproducible_science_open_dataset_r6_s(a_reproducible_science_open_dataset_r6_e, produce: JpipeProduce) -> bool:
    """[strategy] Each group_id holds one distinct text and one distinct emotion"""
    return all([a_reproducible_science_open_dataset_r6_e])


@jpipe_link("deployable:reproducible_science:provenance:assembleConclusion")
@jpipe(produce=["a_reproducible_science_provenance_assembleConclusion"], consume=[])
def reproducible_science_provenance_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The data's origin is on the record (G3.3)"""
    produce("a_reproducible_science_provenance_assembleConclusion", True)
    return True


@jpipe_link("deployable:reproducible_science:provenance:assembleStrategy")
@jpipe(consume=['a_reproducible_science_provenance_r23_c', 'a_unified_41', 'a_unified_19'], produce=[])
def reproducible_science_provenance_assembleStrategy(a_reproducible_science_provenance_r23_c, a_unified_41, a_unified_19, produce: JpipeProduce) -> bool:
    """[strategy] Committed generator, frozen artifact, self-describing metrics"""
    return all([a_reproducible_science_provenance_r23_c, a_unified_41, a_unified_19])


@jpipe_link("deployable:reproducible_science:provenance:r23:c")
@jpipe(produce=["a_reproducible_science_provenance_r23_c"], consume=[])
def reproducible_science_provenance_r23_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] A committed generator produced the dataset (R23)"""
    produce("a_reproducible_science_provenance_r23_c", True)
    return True


@jpipe_link("deployable:reproducible_science:provenance:r23:e")
@jpipe(produce=["a_reproducible_science_provenance_r23_e"])
def reproducible_science_provenance_r23_e(produce: JpipeProduce) -> bool:
    """[evidence] data/generate.py is present in the repository"""
    if check_generator_committed():
        produce("a_reproducible_science_provenance_r23_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:provenance:r23:s")
@jpipe(consume=['a_reproducible_science_provenance_r23_e'], produce=[])
def reproducible_science_provenance_r23_s(a_reproducible_science_provenance_r23_e, produce: JpipeProduce) -> bool:
    """[strategy] The dataset generator ships with the repository as a committed script"""
    return all([a_reproducible_science_provenance_r23_e])


@jpipe_link("deployable:reproducible_science:reproducibility:assembleConclusion")
@jpipe(produce=["a_reproducible_science_reproducibility_assembleConclusion"], consume=[])
def reproducible_science_reproducibility_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The experiment is reproducible (G3.1)"""
    produce("a_reproducible_science_reproducibility_assembleConclusion", True)
    return True


@jpipe_link("deployable:reproducible_science:reproducibility:assembleStrategy")
@jpipe(consume=['a_reproducible_science_reproducibility_r10_c', 'a_reproducible_science_reproducibility_r11_c', 'a_unified_41', 'a_unified_44', 'a_unified_16', 'a_unified_19'], produce=[])
def reproducible_science_reproducibility_assembleStrategy(a_reproducible_science_reproducibility_r10_c, a_reproducible_science_reproducibility_r11_c, a_unified_41, a_unified_44, a_unified_16, a_unified_19, produce: JpipeProduce) -> bool:
    """[strategy] Pinned, frozen, seeded, and persisted"""
    return all([a_reproducible_science_reproducibility_r10_c, a_reproducible_science_reproducibility_r11_c, a_unified_41, a_unified_44, a_unified_16, a_unified_19])


@jpipe_link("deployable:reproducible_science:reproducibility:r10:c")
@jpipe(produce=["a_reproducible_science_reproducibility_r10_c"], consume=[])
def reproducible_science_reproducibility_r10_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Dependencies are pinned to exact versions (R10)"""
    produce("a_reproducible_science_reproducibility_r10_c", True)
    return True


@jpipe_link("deployable:reproducible_science:reproducibility:r10:e")
@jpipe(produce=["a_reproducible_science_reproducibility_r10_e"])
def reproducible_science_reproducibility_r10_e(produce: JpipeProduce) -> bool:
    """[evidence] A pinning check over the Pipfile passes"""
    if check_pinned_dependencies():
        produce("a_reproducible_science_reproducibility_r10_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:reproducibility:r10:s")
@jpipe(consume=['a_reproducible_science_reproducibility_r10_e'], produce=[])
def reproducible_science_reproducibility_r10_s(a_reproducible_science_reproducibility_r10_e, produce: JpipeProduce) -> bool:
    """[strategy] Every declared dependency pins an exact == version"""
    return all([a_reproducible_science_reproducibility_r10_e])


@jpipe_link("deployable:reproducible_science:reproducibility:r11:c")
@jpipe(produce=["a_reproducible_science_reproducibility_r11_c"], consume=[])
def reproducible_science_reproducibility_r11_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The environment reconstructs from the committed lock (R11)"""
    produce("a_reproducible_science_reproducibility_r11_c", True)
    return True


@jpipe_link("deployable:reproducible_science:reproducibility:r11:e")
@jpipe(produce=["a_reproducible_science_reproducibility_r11_e"])
def reproducible_science_reproducibility_r11_e(produce: JpipeProduce) -> bool:
    """[evidence] pipenv verify confirms the lock is up to date"""
    if check_lock_current():
        produce("a_reproducible_science_reproducibility_r11_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:reproducibility:r11:s")
@jpipe(consume=['a_reproducible_science_reproducibility_r11_e'], produce=[])
def reproducible_science_reproducibility_r11_s(a_reproducible_science_reproducibility_r11_e, produce: JpipeProduce) -> bool:
    """[strategy] The committed Pipfile.lock is consistent with the Pipfile"""
    return all([a_reproducible_science_reproducibility_r11_e])

