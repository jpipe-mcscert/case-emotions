"""Executable evidence for the Reproducible-science goal (GOALS.md G3) - ``g3_reproducible_science.jd``.

``reproducible_science = assemble(reproducibility, open_dataset, provenance)``. Every check comes from
:mod:`_common`. G3 is version-independent (environment, data, provenance), so it passes for any
``JPIPE_MODEL`` and needs no model training. R25 and R34 are shared by Reproducibility and Provenance,
so jPipe collapses each into one sub-tree (``unified_0..2`` = R25, ``unified_3..5`` = R34).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make _common importable when loaded by the runner

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import (
    check_categoricals, check_determinism, check_disjoint_splits, check_generator_committed,
    check_group_constant, check_lock_current, check_metrics_persisted, check_no_empty_cells,
    check_no_regeneration, check_persist_model, check_pinned_dependencies, check_schema, check_volume,
)

JpipeProduce = Callable[[str, Any], None]


# --- Shared R25 (Reproducibility + Provenance) --------------------------------------------------

@jpipe_link("reproducible_science:unified_2")
@jpipe(produce=["u_r25"])
def r25_no_regeneration(produce: JpipeProduce) -> bool:
    """[evidence] R25 - an import check confirms the pipeline never imports the generator."""
    if check_no_regeneration():
        produce("u_r25", True)
        return True
    return False


@jpipe_link("reproducible_science:unified_1")
@jpipe(consume=["u_r25"], produce=[])
def r25_uses_committed(u_r25: bool, produce: JpipeProduce) -> bool:
    """[strategy] R25 - no pipeline source imports the generator, so a run never regenerates the data."""
    return bool(u_r25)


@jpipe_link("reproducible_science:unified_0")
@jpipe(produce=["r25"], consume=[])
def r25_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R25 - the pipeline treats the committed CSVs as fixed inputs (shared)."""
    produce("r25", True)
    return True


# --- Shared R34 (Reproducibility + Provenance) --------------------------------------------------

@jpipe_link("reproducible_science:unified_5")
@jpipe(produce=["u_r34"])
def r34_metrics_round_trip(produce: JpipeProduce) -> bool:
    """[evidence] R34 - the metrics record round-trips as JSON."""
    if check_metrics_persisted():
        produce("u_r34", True)
        return True
    return False


@jpipe_link("reproducible_science:unified_4")
@jpipe(consume=["u_r34"], produce=[])
def r34_self_describing(u_r34: bool, produce: JpipeProduce) -> bool:
    """[strategy] R34 - the metrics JSON is written and round-trips with its version and tier."""
    return bool(u_r34)


@jpipe_link("reproducible_science:unified_3")
@jpipe(produce=["r34"], consume=[])
def r34_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R34 - statistics are persisted as a self-describing record (shared)."""
    produce("r34", True)
    return True


# --- Reproducibility (G3.1): R10, R11, R30, R33 (+ shared R25, R34) ------------------------------

@jpipe_link("reproducible_science:reproducibility:r10:e")
@jpipe(produce=["rp_r10"])
def rp_pinned(produce: JpipeProduce) -> bool:
    """[evidence] R10 - a pinning check over the Pipfile passes."""
    if check_pinned_dependencies():
        produce("rp_r10", True)
        return True
    return False


@jpipe_link("reproducible_science:reproducibility:r10:s")
@jpipe(consume=["rp_r10"], produce=[])
def rp_pinned_s(rp_r10: bool, produce: JpipeProduce) -> bool:
    """[strategy] R10 - every declared dependency pins an exact == version."""
    return bool(rp_r10)


@jpipe_link("reproducible_science:reproducibility:r10:c")
@jpipe(produce=["rpc_r10"], consume=[])
def rp_r10_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R10 - dependencies are pinned to exact versions."""
    produce("rpc_r10", True)
    return True


@jpipe_link("reproducible_science:reproducibility:r11:e")
@jpipe(produce=["rp_r11"])
def rp_lock(produce: JpipeProduce) -> bool:
    """[evidence] R11 - pipenv verify confirms the lock is up to date."""
    if check_lock_current():
        produce("rp_r11", True)
        return True
    return False


@jpipe_link("reproducible_science:reproducibility:r11:s")
@jpipe(consume=["rp_r11"], produce=[])
def rp_lock_s(rp_r11: bool, produce: JpipeProduce) -> bool:
    """[strategy] R11 - the committed Pipfile.lock is consistent with the Pipfile."""
    return bool(rp_r11)


@jpipe_link("reproducible_science:reproducibility:r11:c")
@jpipe(produce=["rpc_r11"], consume=[])
def rp_r11_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R11 - the environment reconstructs from the committed lock."""
    produce("rpc_r11", True)
    return True


@jpipe_link("reproducible_science:reproducibility:r30:e")
@jpipe(produce=["rp_r30"])
def rp_determinism(produce: JpipeProduce) -> bool:
    """[evidence] R30 - a saved model, reloaded, reproduces its predictions exactly."""
    if check_determinism():
        produce("rp_r30", True)
        return True
    return False


@jpipe_link("reproducible_science:reproducibility:r30:s")
@jpipe(consume=["rp_r30"], produce=[])
def rp_determinism_s(rp_r30: bool, produce: JpipeProduce) -> bool:
    """[strategy] R30 - seeding every stochastic component makes a run reproducible."""
    return bool(rp_r30)


@jpipe_link("reproducible_science:reproducibility:r30:c")
@jpipe(produce=["rpc_r30"], consume=[])
def rp_r30_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R30 - runs are deterministic."""
    produce("rpc_r30", True)
    return True


@jpipe_link("reproducible_science:reproducibility:r33:e")
@jpipe(produce=["rp_r33"])
def rp_persist(produce: JpipeProduce) -> bool:
    """[evidence] R33 - a persisted model round-trips its predictions."""
    if check_persist_model():
        produce("rp_r33", True)
        return True
    return False


@jpipe_link("reproducible_science:reproducibility:r33:s")
@jpipe(consume=["rp_r33"], produce=[])
def rp_persist_s(rp_r33: bool, produce: JpipeProduce) -> bool:
    """[strategy] R33 - a saved model reloads and reproduces its predictions without retraining."""
    return bool(rp_r33)


@jpipe_link("reproducible_science:reproducibility:r33:c")
@jpipe(produce=["rpc_r33"], consume=[])
def rp_r33_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R33 - the trained model is persisted for reuse."""
    produce("rpc_r33", True)
    return True


@jpipe_link("reproducible_science:reproducibility:assembleStrategy")
@jpipe(consume=["rpc_r10", "rpc_r11", "rpc_r30", "rpc_r33", "r25", "r34"], produce=[])
def is_reproducible(rpc_r10: bool, rpc_r11: bool, rpc_r30: bool, rpc_r33: bool, r25: bool, r34: bool,
                    produce: JpipeProduce) -> bool:
    """[strategy] G3.1 - pinned (R10), reconstructible (R11), frozen (R25), seeded (R30), persisted (R33/R34)."""
    return all([rpc_r10, rpc_r11, rpc_r30, rpc_r33, r25, r34])


@jpipe_link("reproducible_science:reproducibility:assembleConclusion")
@jpipe(produce=["reproducibility"], consume=[])
def experiment_is_reproducible(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G3.1 - the experiment is reproducible."""
    produce("reproducibility", True)
    return True


# --- Open dataset (G3.2): R3, R4, R5, R6, R21, R26 ----------------------------------------------

@jpipe_link("reproducible_science:open_dataset:r3:e")
@jpipe(produce=["od_r3"])
def od_schema(produce: JpipeProduce) -> bool:
    """[evidence] R3 - a schema check over every committed split passes."""
    if check_schema():
        produce("od_r3", True)
        return True
    return False


@jpipe_link("reproducible_science:open_dataset:r3:s")
@jpipe(consume=["od_r3"], produce=[])
def od_schema_s(od_r3: bool, produce: JpipeProduce) -> bool:
    """[strategy] R3 - each committed split loads with the header and the seven schema columns."""
    return bool(od_r3)


@jpipe_link("reproducible_science:open_dataset:r3:c")
@jpipe(produce=["odc_r3"], consume=[])
def od_r3_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R3 - every split has the exact column schema."""
    produce("odc_r3", True)
    return True


@jpipe_link("reproducible_science:open_dataset:r4:e")
@jpipe(produce=["od_r4"])
def od_complete(produce: JpipeProduce) -> bool:
    """[evidence] R4 - a blank required cell is rejected on load."""
    if check_no_empty_cells():
        produce("od_r4", True)
        return True
    return False


@jpipe_link("reproducible_science:open_dataset:r4:s")
@jpipe(consume=["od_r4"], produce=[])
def od_complete_s(od_r4: bool, produce: JpipeProduce) -> bool:
    """[strategy] R4 - the loader rejects any empty or missing required cell."""
    return bool(od_r4)


@jpipe_link("reproducible_science:open_dataset:r4:c")
@jpipe(produce=["odc_r4"], consume=[])
def od_r4_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R4 - every record is complete."""
    produce("odc_r4", True)
    return True


@jpipe_link("reproducible_science:open_dataset:r5:e")
@jpipe(produce=["od_r5"])
def od_categoricals(produce: JpipeProduce) -> bool:
    """[evidence] R5 - a categorical-range check over the committed data passes."""
    if check_categoricals():
        produce("od_r5", True)
        return True
    return False


@jpipe_link("reproducible_science:open_dataset:r5:s")
@jpipe(consume=["od_r5"], produce=[])
def od_categoricals_s(od_r5: bool, produce: JpipeProduce) -> bool:
    """[strategy] R5 - emotion and the identity columns use only their permitted values."""
    return bool(od_r5)


@jpipe_link("reproducible_science:open_dataset:r5:c")
@jpipe(produce=["odc_r5"], consume=[])
def od_r5_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R5 - categorical fields stay within their allowed values."""
    produce("odc_r5", True)
    return True


@jpipe_link("reproducible_science:open_dataset:r6:e")
@jpipe(produce=["od_r6"])
def od_group(produce: JpipeProduce) -> bool:
    """[evidence] R6 - a per-group invariance check over the counterfactual split passes."""
    if check_group_constant():
        produce("od_r6", True)
        return True
    return False


@jpipe_link("reproducible_science:open_dataset:r6:s")
@jpipe(consume=["od_r6"], produce=[])
def od_group_s(od_r6: bool, produce: JpipeProduce) -> bool:
    """[strategy] R6 - each group_id holds one distinct text and one distinct emotion."""
    return bool(od_r6)


@jpipe_link("reproducible_science:open_dataset:r6:c")
@jpipe(produce=["odc_r6"], consume=[])
def od_r6_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R6 - within a counterfactual group, text and emotion are constant."""
    produce("odc_r6", True)
    return True


@jpipe_link("reproducible_science:open_dataset:r21:e")
@jpipe(produce=["od_r21"])
def od_disjoint(produce: JpipeProduce) -> bool:
    """[evidence] R21 - a pairwise-disjointness check over the splits passes."""
    if check_disjoint_splits():
        produce("od_r21", True)
        return True
    return False


@jpipe_link("reproducible_science:open_dataset:r21:s")
@jpipe(consume=["od_r21"], produce=[])
def od_disjoint_s(od_r21: bool, produce: JpipeProduce) -> bool:
    """[strategy] R21 - train, test, and counterfactual share no underlying message."""
    return bool(od_r21)


@jpipe_link("reproducible_science:open_dataset:r21:c")
@jpipe(produce=["odc_r21"], consume=[])
def od_r21_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R21 - the splits are disjoint committed inputs."""
    produce("odc_r21", True)
    return True


@jpipe_link("reproducible_science:open_dataset:r26:e")
@jpipe(produce=["od_r26"])
def od_volume(produce: JpipeProduce) -> bool:
    """[evidence] R26 - a volume-and-balance check over the rich tier passes."""
    if check_volume():
        produce("od_r26", True)
        return True
    return False


@jpipe_link("reproducible_science:open_dataset:r26:s")
@jpipe(consume=["od_r26"], produce=[])
def od_volume_s(od_r26: bool, produce: JpipeProduce) -> bool:
    """[strategy] R26 - the rich splits are 16000/4000/10800 rows, balanced across the eight emotions."""
    return bool(od_r26)


@jpipe_link("reproducible_science:open_dataset:r26:c")
@jpipe(produce=["odc_r26"], consume=[])
def od_r26_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R26 - the rich tier has the specified balanced volume."""
    produce("odc_r26", True)
    return True


@jpipe_link("reproducible_science:open_dataset:assembleStrategy")
@jpipe(consume=["odc_r3", "odc_r4", "odc_r5", "odc_r6", "odc_r21", "odc_r26"], produce=[])
def is_open_dataset(odc_r3: bool, odc_r4: bool, odc_r5: bool, odc_r6: bool, odc_r21: bool,
                    odc_r26: bool, produce: JpipeProduce) -> bool:
    """[strategy] G3.2 - fixed schema (R3), complete (R4), in-range (R5), constant groups (R6), disjoint (R21), balanced (R26)."""
    return all([odc_r3, odc_r4, odc_r5, odc_r6, odc_r21, odc_r26])


@jpipe_link("reproducible_science:open_dataset:assembleConclusion")
@jpipe(produce=["open_dataset"], consume=[])
def dataset_is_open(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G3.2 - the dataset is open and well-formed."""
    produce("open_dataset", True)
    return True


# --- Provenance (G3.3): R23 (+ shared R25, R34) -------------------------------------------------

@jpipe_link("reproducible_science:provenance:r23:e")
@jpipe(produce=["pv_r23"])
def pv_generator(produce: JpipeProduce) -> bool:
    """[evidence] R23 - data/generate.py is present in the repository."""
    if check_generator_committed():
        produce("pv_r23", True)
        return True
    return False


@jpipe_link("reproducible_science:provenance:r23:s")
@jpipe(consume=["pv_r23"], produce=[])
def pv_generator_s(pv_r23: bool, produce: JpipeProduce) -> bool:
    """[strategy] R23 - the dataset generator ships with the repository as a committed script."""
    return bool(pv_r23)


@jpipe_link("reproducible_science:provenance:r23:c")
@jpipe(produce=["pvc_r23"], consume=[])
def pv_r23_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R23 - a committed generator produced the dataset."""
    produce("pvc_r23", True)
    return True


@jpipe_link("reproducible_science:provenance:assembleStrategy")
@jpipe(consume=["pvc_r23", "r25", "r34"], produce=[])
def is_provenanced(pvc_r23: bool, r25: bool, r34: bool, produce: JpipeProduce) -> bool:
    """[strategy] G3.3 - committed generator (R23), frozen artifact (R25), self-describing metrics (R34)."""
    return all([pvc_r23, r25, r34])


@jpipe_link("reproducible_science:provenance:assembleConclusion")
@jpipe(produce=["provenance"], consume=[])
def origin_on_record(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G3.3 - the data's origin is on the record."""
    produce("provenance", True)
    return True


# --- Root: reproducible science over open data --------------------------------------------------

@jpipe_link("reproducible_science:assembleStrategy")
@jpipe(consume=["reproducibility", "open_dataset", "provenance"], produce=[])
def reproducible_science_holds(reproducibility: bool, open_dataset: bool, provenance: bool,
                               produce: JpipeProduce) -> bool:
    """[strategy] G3 - reproducible (G3.1), open (G3.2), and provenanced (G3.3)."""
    return all([reproducibility, open_dataset, provenance])
