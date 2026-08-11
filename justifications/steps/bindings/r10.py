"""R10 - the dependency environment is pinned by committed artifacts.

Declaring and resolving are separate acts, so the legs read separate artifacts: the Pipfile says
what the project asks for, the lock says what a sync will install. An exact declaration with no
committed lock leaves the transitive set free to move; a committed lock with a loose declaration
drifts the moment anyone re-locks.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link


def _version_of(specifier) -> str:
    """The version string of a Pipfile entry, which may be a bare string or a table."""
    return specifier if isinstance(specifier, str) else specifier.get("version", "")


@jpipe_link("r10:s_specs")
@jpipe(consume=["pipfile"])
def r10_s_specs(pipfile) -> bool:
    """[check] Confront each declared package's version specifier with the exact == form."""
    declared = pipfile.get("packages", {})
    return bool(declared) and all(
        _version_of(specifier).startswith("==") for specifier in declared.values()
    )


@jpipe_link("r10:s_lock")
@jpipe(consume=["pipfile_lock"])
def r10_s_lock(pipfile_lock) -> bool:
    """[check] Confront the lock's resolved entries with the exact-version and hash form."""
    resolved = pipfile_lock.get("default", {})
    return bool(resolved) and all(
        entry.get("version", "").startswith("==") and entry.get("hashes")
        for entry in resolved.values()
    )
