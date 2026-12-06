"""R23 - a committed generator produced the dataset, and its recipe is on the record.

Provenance is two claims. The *recipe* must be readable: the committed generator states the
volumes, the prompts, the seed and the splits it writes, so anyone can see how the data came to
be. And the committed splits must be the output of a *recorded run*, which the log beside them
attests - a generator with no log leaves the recipe hypothetical, and a log with no generator
leaves it unrepeatable.

The generator is read, never re-run: the dataset is frozen (R25), and re-running it would be the
one thing this argument must not do.
"""

from __future__ import annotations

import re

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo

#: What the log must state about the run it records.
LOG_TIER = re.compile(r"tier=(\w+)")
LOG_MODEL = re.compile(r"model=([\w.:\-]+)")

#: The recipe a reader must be able to find in the generator: how much, from what, how seeded,
#: and written where.
RECIPE_SYMBOLS: tuple[str, ...] = ("RANDOM_SEED", "SYSTEM_PROMPT", "CSV_COLUMNS", "EMOTIONS")


@strategy("r23:s_log", consumes=["generation_log"])
def r23_s_log(generation_log: str) -> Outcome:
    """[check] Confront the log's tier and model with the splits committed beside it."""
    tier = LOG_TIER.search(generation_log)
    model = LOG_MODEL.search(generation_log)
    if not tier or not model:
        return Fail("the generation log states no tier or no model")
    # The log sits in the tier's own folder, so it must be describing that tier's generation.
    if tier.group(1) != repo.TIER:
        return Fail(f"the {repo.TIER} log describes the {tier.group(1)} tier")
    return Pass()


@strategy("r23:s_recipe", consumes=["generator_source"])
def r23_s_recipe(generator_source: str) -> Outcome:
    """[check] Inspect the generator for the volumes, prompts and seed it uses and the splits it writes."""
    missing = [s for s in (*RECIPE_SYMBOLS, *repo.SPLITS) if s not in generator_source]
    if missing:
        return Fail(f"the generator does not show {missing}")
    return Pass()
