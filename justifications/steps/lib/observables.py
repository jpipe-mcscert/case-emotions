"""What the assurance case observes that is not a file of the repository.

jpipe-runner observes files and globs on its own. R11's evidence is the environment a
``pipenv sync`` produced: the distributions installed beside the interpreter the runner runs in.
They live outside the repository, under a virtualenv whose path differs on every machine, so no
path relative to the step library can name them. :class:`InstalledEnvironment` observes them
instead, and the report records their SHA-256 like any artifact's.

This module is imported, never loaded by ``jpipe-runner`` - it defines no bound node.
"""

from __future__ import annotations

from dataclasses import dataclass

from jpipe_runner import Context, Observable, Sighting

from steps.lib import repo


@dataclass(frozen=True)
class InstalledEnvironment(Observable):
    """The distributions installed in the interpreter the argument runs in, name to version."""

    shape = "cylinder"

    def describe(self, context: Context) -> str:
        """How the report names it."""
        return "python-environment:installed-distributions"

    def observe(self, context: Context) -> Sighting:
        """The installed distributions, read now."""
        installed = repo.installed_distributions()
        if not installed:
            return Sighting.unreachable(
                self.describe(context), "the installed distributions", "list nothing"
            )
        return Sighting.of(self.describe(context), installed)
