"""The stage-marker convention the entry points are held to (CLAUDE.md, R28).

Shared by R27, which confronts a run's step records with the markers, and R28, which reads the
markers themselves. This module is imported, never loaded by ``jpipe-runner`` - it binds nothing.
"""

from __future__ import annotations

import re

#: A stage marker in an entry point's source: ``# Step N - <what the stage does>``.
MARKER: re.Pattern[str] = re.compile(r"^\s*#\s*Step\s+(\d+)\s*-", re.MULTILINE)
