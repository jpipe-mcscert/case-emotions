"""Deployable bindings (efficiency) - generated from models/deployable.json (one node = one @jpipe_link).
Part of the single entry point `deployable`; loaded together via `-l 'steps/deployable/*.py'`.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Callable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link
from _common import check_cpu_only
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:efficiency:assembleConclusion")
@jpipe(produce=["a_efficiency_assembleConclusion"], consume=[])
def efficiency_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The tutorial is efficient / Green AI (G6)"""
    produce("a_efficiency_assembleConclusion", True)
    return True


@jpipe_link("deployable:efficiency:assembleStrategy")
@jpipe(consume=['a_efficiency_r9_c', 'a_unified_19', 'a_unified_22'], produce=[])
def efficiency_assembleStrategy(a_efficiency_r9_c, a_unified_19, a_unified_22, produce: JpipeProduce) -> bool:
    """[strategy] CPU-only, no GPU or network, over interpretable TF-IDF + linear features"""
    return all([a_efficiency_r9_c, a_unified_19, a_unified_22])


@jpipe_link("deployable:efficiency:r9:c")
@jpipe(produce=["a_efficiency_r9_c"], consume=[])
def efficiency_r9_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The pipeline runs CPU-only, no GPU and no network (R9)"""
    produce("a_efficiency_r9_c", True)
    return True


@jpipe_link("deployable:efficiency:r9:e")
@jpipe(produce=["a_efficiency_r9_e"])
def efficiency_r9_e(produce: JpipeProduce) -> bool:
    """[evidence] A dependency/import-hygiene check confirms the CPU-only stack"""
    if check_cpu_only():
        produce("a_efficiency_r9_e", True)
        return True
    return False


@jpipe_link("deployable:efficiency:r9:s")
@jpipe(consume=['a_efficiency_r9_e'], produce=[])
def efficiency_r9_s(a_efficiency_r9_e, produce: JpipeProduce) -> bool:
    """[strategy] The declared dependencies are the CPU-only stack; no GPU or network libraries"""
    return all([a_efficiency_r9_e])

