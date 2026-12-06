"""R10 - the dependency environment is pinned by committed artifacts.

Declaring and resolving are separate acts, so the legs read separate artifacts: the Pipfile says
what the project asks for, the lock says what a sync will install. An exact declaration with no
committed lock leaves the transitive set free to move; a committed lock with a loose declaration
drifts the moment anyone re-locks.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy


def _version_of(specifier) -> str:
    """The version string of a Pipfile entry, which may be a bare string or a table."""
    return specifier if isinstance(specifier, str) else specifier.get("version", "")


@strategy("r10:s_specs", consumes=["pipfile"])
def r10_s_specs(pipfile: dict) -> Outcome:
    """[check] Confront each declared package's version specifier with the exact == form."""
    declared = pipfile.get("packages", {})
    if not declared:
        return Fail("the Pipfile declares no package")
    loose = sorted(name for name, spec in declared.items() if not _version_of(spec).startswith("=="))
    if loose:
        return Fail(f"not pinned with ==: {loose}")
    return Pass()


@strategy("r10:s_lock", consumes=["pipfile_lock"])
def r10_s_lock(pipfile_lock: dict) -> Outcome:
    """[check] Confront the lock's resolved entries with the exact-version and hash form."""
    resolved = pipfile_lock.get("default", {})
    if not resolved:
        return Fail("the lock resolves no runtime distribution")
    loose = sorted(
        name
        for name, entry in resolved.items()
        if not (entry.get("version", "").startswith("==") and entry.get("hashes"))
    )
    if loose:
        return Fail(f"resolved without an exact version and hashes: {loose}")
    return Pass()
