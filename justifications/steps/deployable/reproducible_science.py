"""Deployable bindings - the Reproducible-science branch (GOALS.md G3): reproducibility, open dataset,
provenance. R33/R34 are shared with FATES (bound in ``shared.py`` as `a_unified_7`/`a_unified_10`); R25
is shared within this branch (reproducibility + provenance) as the `reproducible_science:unified_*`
sub-tree, bound here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # steps/ (for _common)

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import (
    check_categoricals, check_determinism, check_disjoint_splits, check_generator_committed,
    check_group_constant, check_lock_current, check_no_empty_cells, check_no_regeneration,
    check_pinned_dependencies, check_schema, check_volume,
)

JpipeProduce = Callable[[str, Any], None]


# --- R25 frozen dataset (shared by reproducibility + provenance) --------------------------------

@jpipe_link("deployable:reproducible_science:unified_2")
@jpipe(produce=["a_reproducible_science_unified_2"])
def rs_unified_2(produce: JpipeProduce) -> bool:
    """[evidence] R25 - an import check confirms the pipeline never imports the generator."""
    if check_no_regeneration():
        produce("a_reproducible_science_unified_2", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:unified_1")
@jpipe(consume=["a_reproducible_science_unified_2"], produce=[])
def rs_unified_1(a_reproducible_science_unified_2: bool, produce: JpipeProduce) -> bool:
    """[strategy] R25 - no pipeline source imports the generator, so a run never regenerates the data."""
    return bool(a_reproducible_science_unified_2)


@jpipe_link("deployable:reproducible_science:unified_0")
@jpipe(produce=["a_reproducible_science_unified_0"], consume=[])
def rs_unified_0(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R25 - the committed CSVs are treated as fixed inputs (shared)."""
    produce("a_reproducible_science_unified_0", True)
    return True


# --- Reproducibility (G3.1): R10, R11, R30 (+ shared R25/R33/R34) --------------------------------

@jpipe_link("deployable:reproducible_science:reproducibility:r10:e")
@jpipe(produce=["a_rs_repro_r10_e"])
def rs_repro_r10_e(produce: JpipeProduce) -> bool:
    """[evidence] R10 - a pinning check over the Pipfile passes."""
    if check_pinned_dependencies():
        produce("a_rs_repro_r10_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:reproducibility:r10:s")
@jpipe(consume=["a_rs_repro_r10_e"], produce=[])
def rs_repro_r10_s(a_rs_repro_r10_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R10 - every declared dependency pins an exact == version."""
    return bool(a_rs_repro_r10_e)


@jpipe_link("deployable:reproducible_science:reproducibility:r10:c")
@jpipe(produce=["a_rs_repro_r10_c"], consume=[])
def rs_repro_r10_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R10 - dependencies are pinned to exact versions."""
    produce("a_rs_repro_r10_c", True)
    return True


@jpipe_link("deployable:reproducible_science:reproducibility:r11:e")
@jpipe(produce=["a_rs_repro_r11_e"])
def rs_repro_r11_e(produce: JpipeProduce) -> bool:
    """[evidence] R11 - pipenv verify confirms the lock is up to date."""
    if check_lock_current():
        produce("a_rs_repro_r11_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:reproducibility:r11:s")
@jpipe(consume=["a_rs_repro_r11_e"], produce=[])
def rs_repro_r11_s(a_rs_repro_r11_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R11 - the committed Pipfile.lock is consistent with the Pipfile."""
    return bool(a_rs_repro_r11_e)


@jpipe_link("deployable:reproducible_science:reproducibility:r11:c")
@jpipe(produce=["a_rs_repro_r11_c"], consume=[])
def rs_repro_r11_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R11 - the environment reconstructs from the committed lock."""
    produce("a_rs_repro_r11_c", True)
    return True


@jpipe_link("deployable:reproducible_science:reproducibility:r30:e")
@jpipe(produce=["a_rs_repro_r30_e"])
def rs_repro_r30_e(produce: JpipeProduce) -> bool:
    """[evidence] R30 - a saved model, reloaded, reproduces its predictions exactly."""
    if check_determinism():
        produce("a_rs_repro_r30_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:reproducibility:r30:s")
@jpipe(consume=["a_rs_repro_r30_e"], produce=[])
def rs_repro_r30_s(a_rs_repro_r30_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R30 - seeding every stochastic component makes a run reproducible."""
    return bool(a_rs_repro_r30_e)


@jpipe_link("deployable:reproducible_science:reproducibility:r30:c")
@jpipe(produce=["a_rs_repro_r30_c"], consume=[])
def rs_repro_r30_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R30 - runs are deterministic."""
    produce("a_rs_repro_r30_c", True)
    return True


@jpipe_link("deployable:reproducible_science:reproducibility:assembleStrategy")
@jpipe(consume=["a_rs_repro_r10_c", "a_rs_repro_r11_c", "a_reproducible_science_unified_0",
                "a_rs_repro_r30_c", "a_unified_7", "a_unified_10"], produce=[])
def rs_reproducibility_assembleStrategy(a_rs_repro_r10_c: bool, a_rs_repro_r11_c: bool,
                                        a_reproducible_science_unified_0: bool, a_rs_repro_r30_c: bool,
                                        a_unified_7: bool, a_unified_10: bool,
                                        produce: JpipeProduce) -> bool:
    """[strategy] G3.1 - pinned (R10), reconstructible (R11), frozen (R25), seeded (R30), persisted (R33/R34)."""
    return all([a_rs_repro_r10_c, a_rs_repro_r11_c, a_reproducible_science_unified_0,
                a_rs_repro_r30_c, a_unified_7, a_unified_10])


@jpipe_link("deployable:reproducible_science:reproducibility:assembleConclusion")
@jpipe(produce=["a_reproducible_science_reproducibility_assembleConclusion"], consume=[])
def rs_reproducibility_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G3.1 - the experiment is reproducible."""
    produce("a_reproducible_science_reproducibility_assembleConclusion", True)
    return True


# --- Open dataset (G3.2): R3, R4, R5, R6, R21, R26 ----------------------------------------------

@jpipe_link("deployable:reproducible_science:open_dataset:r3:e")
@jpipe(produce=["a_rs_od_r3_e"])
def rs_od_r3_e(produce: JpipeProduce) -> bool:
    """[evidence] R3 - a schema check over every committed split passes."""
    if check_schema():
        produce("a_rs_od_r3_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r3:s")
@jpipe(consume=["a_rs_od_r3_e"], produce=[])
def rs_od_r3_s(a_rs_od_r3_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R3 - each committed split loads with the header and the seven schema columns."""
    return bool(a_rs_od_r3_e)


@jpipe_link("deployable:reproducible_science:open_dataset:r3:c")
@jpipe(produce=["a_rs_od_r3_c"], consume=[])
def rs_od_r3_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R3 - every split has the exact column schema."""
    produce("a_rs_od_r3_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:r4:e")
@jpipe(produce=["a_rs_od_r4_e"])
def rs_od_r4_e(produce: JpipeProduce) -> bool:
    """[evidence] R4 - a blank required cell is rejected on load."""
    if check_no_empty_cells():
        produce("a_rs_od_r4_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r4:s")
@jpipe(consume=["a_rs_od_r4_e"], produce=[])
def rs_od_r4_s(a_rs_od_r4_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R4 - the loader rejects any empty or missing required cell."""
    return bool(a_rs_od_r4_e)


@jpipe_link("deployable:reproducible_science:open_dataset:r4:c")
@jpipe(produce=["a_rs_od_r4_c"], consume=[])
def rs_od_r4_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R4 - every record is complete."""
    produce("a_rs_od_r4_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:r5:e")
@jpipe(produce=["a_rs_od_r5_e"])
def rs_od_r5_e(produce: JpipeProduce) -> bool:
    """[evidence] R5 - a categorical-range check over the committed data passes."""
    if check_categoricals():
        produce("a_rs_od_r5_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r5:s")
@jpipe(consume=["a_rs_od_r5_e"], produce=[])
def rs_od_r5_s(a_rs_od_r5_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R5 - emotion and the identity columns use only their permitted values."""
    return bool(a_rs_od_r5_e)


@jpipe_link("deployable:reproducible_science:open_dataset:r5:c")
@jpipe(produce=["a_rs_od_r5_c"], consume=[])
def rs_od_r5_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R5 - categorical fields stay within their allowed values."""
    produce("a_rs_od_r5_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:r6:e")
@jpipe(produce=["a_rs_od_r6_e"])
def rs_od_r6_e(produce: JpipeProduce) -> bool:
    """[evidence] R6 - a per-group invariance check over the counterfactual split passes."""
    if check_group_constant():
        produce("a_rs_od_r6_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r6:s")
@jpipe(consume=["a_rs_od_r6_e"], produce=[])
def rs_od_r6_s(a_rs_od_r6_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R6 - each group_id holds one distinct text and one distinct emotion."""
    return bool(a_rs_od_r6_e)


@jpipe_link("deployable:reproducible_science:open_dataset:r6:c")
@jpipe(produce=["a_rs_od_r6_c"], consume=[])
def rs_od_r6_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R6 - within a counterfactual group, text and emotion are constant."""
    produce("a_rs_od_r6_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:r21:e")
@jpipe(produce=["a_rs_od_r21_e"])
def rs_od_r21_e(produce: JpipeProduce) -> bool:
    """[evidence] R21 - a pairwise-disjointness check over the splits passes."""
    if check_disjoint_splits():
        produce("a_rs_od_r21_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r21:s")
@jpipe(consume=["a_rs_od_r21_e"], produce=[])
def rs_od_r21_s(a_rs_od_r21_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R21 - train, test, and counterfactual share no underlying message."""
    return bool(a_rs_od_r21_e)


@jpipe_link("deployable:reproducible_science:open_dataset:r21:c")
@jpipe(produce=["a_rs_od_r21_c"], consume=[])
def rs_od_r21_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R21 - the splits are disjoint committed inputs."""
    produce("a_rs_od_r21_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:r26:e")
@jpipe(produce=["a_rs_od_r26_e"])
def rs_od_r26_e(produce: JpipeProduce) -> bool:
    """[evidence] R26 - a volume-and-balance check over the rich tier passes."""
    if check_volume():
        produce("a_rs_od_r26_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:open_dataset:r26:s")
@jpipe(consume=["a_rs_od_r26_e"], produce=[])
def rs_od_r26_s(a_rs_od_r26_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R26 - the rich splits are 16000/4000/10800 rows, balanced across the eight emotions."""
    return bool(a_rs_od_r26_e)


@jpipe_link("deployable:reproducible_science:open_dataset:r26:c")
@jpipe(produce=["a_rs_od_r26_c"], consume=[])
def rs_od_r26_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R26 - the rich tier has the specified balanced volume."""
    produce("a_rs_od_r26_c", True)
    return True


@jpipe_link("deployable:reproducible_science:open_dataset:assembleStrategy")
@jpipe(consume=["a_rs_od_r3_c", "a_rs_od_r4_c", "a_rs_od_r5_c", "a_rs_od_r6_c", "a_rs_od_r21_c",
                "a_rs_od_r26_c"], produce=[])
def rs_open_dataset_assembleStrategy(a_rs_od_r3_c: bool, a_rs_od_r4_c: bool, a_rs_od_r5_c: bool,
                                     a_rs_od_r6_c: bool, a_rs_od_r21_c: bool, a_rs_od_r26_c: bool,
                                     produce: JpipeProduce) -> bool:
    """[strategy] G3.2 - schema (R3), complete (R4), in-range (R5), constant groups (R6), disjoint (R21), balanced (R26)."""
    return all([a_rs_od_r3_c, a_rs_od_r4_c, a_rs_od_r5_c, a_rs_od_r6_c, a_rs_od_r21_c, a_rs_od_r26_c])


@jpipe_link("deployable:reproducible_science:open_dataset:assembleConclusion")
@jpipe(produce=["a_reproducible_science_open_dataset_assembleConclusion"], consume=[])
def rs_open_dataset_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G3.2 - the dataset is open and well-formed."""
    produce("a_reproducible_science_open_dataset_assembleConclusion", True)
    return True


# --- Provenance (G3.3): R23 (+ shared R25/R34) --------------------------------------------------

@jpipe_link("deployable:reproducible_science:provenance:r23:e")
@jpipe(produce=["a_rs_pv_r23_e"])
def rs_pv_r23_e(produce: JpipeProduce) -> bool:
    """[evidence] R23 - data/generate.py is present in the repository."""
    if check_generator_committed():
        produce("a_rs_pv_r23_e", True)
        return True
    return False


@jpipe_link("deployable:reproducible_science:provenance:r23:s")
@jpipe(consume=["a_rs_pv_r23_e"], produce=[])
def rs_pv_r23_s(a_rs_pv_r23_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R23 - the dataset generator ships with the repository as a committed script."""
    return bool(a_rs_pv_r23_e)


@jpipe_link("deployable:reproducible_science:provenance:r23:c")
@jpipe(produce=["a_rs_pv_r23_c"], consume=[])
def rs_pv_r23_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R23 - a committed generator produced the dataset."""
    produce("a_rs_pv_r23_c", True)
    return True


@jpipe_link("deployable:reproducible_science:provenance:assembleStrategy")
@jpipe(consume=["a_rs_pv_r23_c", "a_reproducible_science_unified_0", "a_unified_10"], produce=[])
def rs_provenance_assembleStrategy(a_rs_pv_r23_c: bool, a_reproducible_science_unified_0: bool,
                                   a_unified_10: bool, produce: JpipeProduce) -> bool:
    """[strategy] G3.3 - committed generator (R23), frozen artifact (R25), self-describing metrics (R34)."""
    return all([a_rs_pv_r23_c, a_reproducible_science_unified_0, a_unified_10])


@jpipe_link("deployable:reproducible_science:provenance:assembleConclusion")
@jpipe(produce=["a_reproducible_science_provenance_assembleConclusion"], consume=[])
def rs_provenance_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G3.3 - the data's origin is on the record."""
    produce("a_reproducible_science_provenance_assembleConclusion", True)
    return True


# --- Reproducible science root (G3) -------------------------------------------------------------

@jpipe_link("deployable:reproducible_science:assembleStrategy")
@jpipe(consume=["a_reproducible_science_reproducibility_assembleConclusion",
                "a_reproducible_science_open_dataset_assembleConclusion",
                "a_reproducible_science_provenance_assembleConclusion"], produce=[])
def rs_assembleStrategy(a_reproducible_science_reproducibility_assembleConclusion: bool,
                        a_reproducible_science_open_dataset_assembleConclusion: bool,
                        a_reproducible_science_provenance_assembleConclusion: bool,
                        produce: JpipeProduce) -> bool:
    """[strategy] G3 - reproducible (G3.1), open (G3.2), and provenanced (G3.3)."""
    return all([a_reproducible_science_reproducibility_assembleConclusion,
                a_reproducible_science_open_dataset_assembleConclusion,
                a_reproducible_science_provenance_assembleConclusion])


@jpipe_link("deployable:reproducible_science:assembleConclusion")
@jpipe(produce=["a_reproducible_science_assembleConclusion"], consume=[])
def rs_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G3 - the science is reproducible over open data."""
    produce("a_reproducible_science_assembleConclusion", True)
    return True
