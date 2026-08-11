"""R11 - a sync from the committed lock installs exactly the pinned versions.

An exact reconstruction needs two things, and they fail apart. The lock must be *authoritative*:
if it were stale against the Pipfile, syncing it would install a set nobody asked for, so one leg
confronts the hash the lock records with the committed Pipfile. And a sync must actually install
what the lock pins, so the other confronts the installed versions with the pinned set.

The environment under argument is the one this process is running in - the runner executes inside
the pipenv environment, so there is nothing to install and nothing to shell out to.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo


@jpipe_link("r11:s_hash")
@jpipe(consume=["pipfile_lock", "pipfile"])
def r11_s_hash(pipfile_lock, pipfile) -> bool:
    """[check] Confront the lock's recorded Pipfile hash with the committed Pipfile."""
    recorded = pipfile_lock.get("_meta", {}).get("hash", {}).get("sha256")
    return bool(recorded) and recorded == repo.pipfile_hash(pipfile)


@jpipe_link("r11:s_compare")
@jpipe(consume=["installed_environment"])
def r11_s_compare(installed_environment) -> bool:
    """[check] Confront the versions a sync installs with the lock's pinned set."""
    lock = repo.pipfile_lock()
    pinned = {
        name.lower(): entry["version"].removeprefix("==")
        for section in ("default", "develop")
        for name, entry in lock.get(section, {}).items()
        if entry.get("version", "").startswith("==")
    }
    return bool(pinned) and all(
        installed_environment.get(name) == version for name, version in pinned.items()
    )
