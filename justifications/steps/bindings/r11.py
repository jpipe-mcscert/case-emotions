"""R11 - a sync from the committed lock installs exactly the pinned versions.

An exact reconstruction needs two things, and they fail apart. The lock must be *authoritative*:
if it were stale against the Pipfile, syncing it would install a set nobody asked for, so one leg
confronts the hash the lock records with the committed Pipfile. And a sync must actually install
what the lock pins, so the other confronts the installed versions with the pinned set.

The environment under argument is the one this process is running in - the runner executes inside
the pipenv environment, so there is nothing to install and nothing to shell out to.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo


@strategy("r11:s_hash", consumes=["pipfile_lock", "pipfile"])
def r11_s_hash(pipfile_lock: dict, pipfile: dict) -> Outcome:
    """[check] Confront the lock's recorded Pipfile hash with the committed Pipfile."""
    recorded = pipfile_lock.get("_meta", {}).get("hash", {}).get("sha256")
    if not recorded:
        return Fail("the lock records no Pipfile hash")
    if recorded != repo.pipfile_hash(pipfile):
        return Fail("the lock was made from another Pipfile: run `pipenv lock`")
    return Pass()


@strategy("r11:s_compare", consumes=["installed_environment", "locked_pins"])
def r11_s_compare(installed_environment: dict, locked_pins: dict) -> Outcome:
    """[check] Confront the versions a sync installs with the lock's pinned set."""
    if not locked_pins:
        return Fail("the lock pins nothing")
    drifted = {
        name: (version, installed_environment.get(name))
        for name, version in locked_pins.items()
        if installed_environment.get(name) != version
    }
    if drifted:
        shown = ", ".join(f"{n} {w} != {i}" for n, (w, i) in sorted(drifted.items())[:5])
        return Fail(f"{len(drifted)} pinned distributions differ (pinned != installed): {shown}")
    return Pass()
