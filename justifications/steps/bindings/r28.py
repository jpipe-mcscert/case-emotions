"""R28 - the ordered pipeline stages are legible in the source.

Legibility fails two ways, so there is a leg each: the markers could be there but out of order or
gappy, or a stage could run with no marker announcing it. The second leg pairs each marker with
the logged step call beside it, because a marker over silent code is a comment, not a stage.
"""

from __future__ import annotations

import re

from jpipe_runner import Fail, Outcome, Pass, strategy

#: The stage marker convention: `# Step N - <what the stage does>` (CLAUDE.md, R28).
MARKER = re.compile(r"^\s*#\s*Step\s+(\d+)\s*-", re.MULTILINE)

#: The logged announcement a marked stage is expected to carry beside it.
STEP_LOG = re.compile(r'logger\.info\(\s*"Step\s+(\d+)\s')


@strategy("r28:s_seq", consumes=["entry_points"])
def r28_s_seq(entry_points: dict) -> Outcome:
    """[check] Confront each entry point's stage markers with a gapless ascending run."""
    if not entry_points:
        return Fail("no entry point to read")
    for name, source in sorted(entry_points.items()):
        numbers = [int(n) for n in MARKER.findall(source)]
        if numbers != list(range(1, len(numbers) + 1)):
            return Fail(f"{name} marks stages {numbers}")
    return Pass()


@strategy("r28:s_pair", consumes=["entry_points"])
def r28_s_pair(entry_points: dict) -> Outcome:
    """[check] Confront each entry point's stage markers with its logged step calls."""
    for name, source in sorted(entry_points.items()):
        marked = {int(n) for n in MARKER.findall(source)}
        logged = {int(n) for n in STEP_LOG.findall(source)}
        if not marked or marked != logged:
            return Fail(f"{name} marks {sorted(marked)} but logs {sorted(logged)}")
    return Pass()
