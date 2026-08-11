"""R9 - the pipeline runs CPU-only, with no GPU and no network access.

A run reaches a GPU or the network only through a capability that is both *present* in the
environment and *invoked* by the code, so the two legs rule each out independently. Both argue
by exclusion against the denylist VALIDATION.md R9 names.

The denylists are restated here rather than imported from ``tests/``: the argument reads the
artifact itself, and two independent readings of one lock are worth more to an assurance case
than one shared constant.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo

#: PyPI *distribution* names carrying a GPU or network capability (SPECS section 3.3).
GPU_NETWORK_DISTRIBUTIONS: frozenset[str] = frozenset(
    {"torch", "tensorflow", "keras", "jax", "jaxlib", "cupy", "triton",
     "requests", "urllib3", "httpx", "aiohttp", "boto3", "botocore"}
)

#: Distribution-name prefixes that mark a vendored GPU runtime - the CUDA libraries ship as
#: ``nvidia-cublas-cu12`` and friends, which no source imports by name.
GPU_DISTRIBUTION_PREFIXES: tuple[str, ...] = ("nvidia-", "cuda-", "rocm-")

#: Top-level *modules* a CPU-only, no-network pipeline must never import. A different
#: namespace from the distributions above, hence a different list.
GPU_NETWORK_MODULES: frozenset[str] = frozenset(
    {"torch", "tensorflow", "keras", "jax", "requests", "urllib", "urllib3", "http",
     "socket", "aiohttp"}
)


@jpipe_link("r9:s_allow")
@jpipe(consume=["pipfile_lock"])
def r9_s_allow(pipfile_lock) -> bool:
    """[check] Confront the lock's resolved distributions with the GPU/network denylist."""
    resolved = repo.resolved_distributions(pipfile_lock)
    offending = (resolved & GPU_NETWORK_DISTRIBUTIONS) | {
        name for name in resolved if name.startswith(GPU_DISTRIBUTION_PREFIXES)
    }
    return not offending


@jpipe_link("r9:s_scan")
@jpipe(consume=["pipeline_imports"])
def r9_s_scan(pipeline_imports) -> bool:
    """[check] Scan every pipeline source file's imports for a GPU or network module."""
    return not any(
        modules & GPU_NETWORK_MODULES for modules in pipeline_imports.values()
    )
