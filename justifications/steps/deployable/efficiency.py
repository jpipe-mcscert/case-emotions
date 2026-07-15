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
from _common import CPU_ONLY_ALLOWLIST, GPU_NETWORK_MODULES, declared_packages, pipeline_imports
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:efficiency:assembleConclusion")
@jpipe(produce=["a_efficiency_assembleConclusion"], consume=[])
def efficiency_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The tutorial is efficient / Green AI (G6)"""
    produce("a_efficiency_assembleConclusion", True)
    return True


@jpipe_link("deployable:efficiency:assembleStrategy")
@jpipe(consume=['a_efficiency_r9_c', 'a_unified_22', 'a_unified_25'], produce=[])
def efficiency_assembleStrategy(a_efficiency_r9_c, a_unified_22, a_unified_25, produce: JpipeProduce) -> bool:
    """[strategy] CPU-only, no GPU or network, over interpretable TF-IDF + linear features"""
    return all([a_efficiency_r9_c, a_unified_22, a_unified_25])


@jpipe_link("deployable:efficiency:r9:c")
@jpipe(produce=["a_efficiency_r9_c"], consume=[])
def efficiency_r9_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The pipeline runs CPU-only, no GPU and no network (R9)"""
    produce("a_efficiency_r9_c", True)
    return True


# --- R9 availability leg: the declared stack offers no GPU or network capability ------------------

@jpipe_link("deployable:efficiency:r9:e_pipfile")
@jpipe(produce=["a_efficiency_r9_pkgs"])
def efficiency_r9_e_pipfile(produce: JpipeProduce) -> bool:
    """[evidence] The committed Pipfile and its [packages] dependency table (surfaces the declared packages)"""
    packages = declared_packages()
    produce("a_efficiency_r9_pkgs", packages)
    return bool(packages)


@jpipe_link("deployable:efficiency:r9:s_allow")
@jpipe(consume=['a_efficiency_r9_pkgs'], produce=[])
def efficiency_r9_s_allow(a_efficiency_r9_pkgs, produce: JpipeProduce) -> bool:
    """[strategy] Confront the declared packages with the CPU-only allowlist; none lies outside it"""
    return set(a_efficiency_r9_pkgs) <= CPU_ONLY_ALLOWLIST


@jpipe_link("deployable:efficiency:r9:sc_stack")
@jpipe(produce=["a_efficiency_r9_sc_stack"], consume=[])
def efficiency_r9_sc_stack(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The declared dependency environment offers no GPU or network capability"""
    produce("a_efficiency_r9_sc_stack", True)
    return True


# --- R9 reachability leg: the code invokes no GPU or network capability ----------------------------

@jpipe_link("deployable:efficiency:r9:e_source")
@jpipe(produce=["a_efficiency_r9_imports"])
def efficiency_r9_e_source(produce: JpipeProduce) -> bool:
    """[evidence] The committed pipeline source (src/ + entry points); surfaces its imported modules"""
    imports = pipeline_imports()
    produce("a_efficiency_r9_imports", imports)
    return bool(imports)


@jpipe_link("deployable:efficiency:r9:s_scan")
@jpipe(consume=['a_efficiency_r9_imports'], produce=[])
def efficiency_r9_s_scan(a_efficiency_r9_imports, produce: JpipeProduce) -> bool:
    """[strategy] Scan the imported modules for a GPU or network module; none is present"""
    return not (set(a_efficiency_r9_imports) & GPU_NETWORK_MODULES)


@jpipe_link("deployable:efficiency:r9:sc_imports")
@jpipe(produce=["a_efficiency_r9_sc_imports"], consume=[])
def efficiency_r9_sc_imports(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The pipeline code invokes no GPU or network capability"""
    produce("a_efficiency_r9_sc_imports", True)
    return True


# --- R9 combine: neither present nor invoked => no runtime path ------------------------------------

@jpipe_link("deployable:efficiency:r9:s")
@jpipe(consume=['a_efficiency_r9_sc_stack', 'a_efficiency_r9_sc_imports'], produce=[])
def efficiency_r9_s(a_efficiency_r9_sc_stack, a_efficiency_r9_sc_imports, produce: JpipeProduce) -> bool:
    """[strategy] Neither a GPU/network capability is present nor is one invoked, so no runtime path exists"""
    return all([a_efficiency_r9_sc_stack, a_efficiency_r9_sc_imports])

