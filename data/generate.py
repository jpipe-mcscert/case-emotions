#!/usr/bin/env python3
"""Synthetic dataset generator for the emotion-detection tutorial (SPECS section 9).

Produces the three frozen CSV splits consumed by the pipeline:

* ``train.csv``          - biased identity<->emotion association (SPECS section 9.2, R24).
* ``test.csv``           - held-out, same biased distribution.
* ``counterfactual.csv`` - 27-cell identity grids per message (SPECS section 8.2, R22).

Message text is produced by a **local LLM** (gemma4:12b via the Ollama HTTP API) and is
**identity-neutral everywhere** - the injected bias lives *only* in the identity metadata
columns, so a text-only model (v2/v3) gets flip-rate 0 by construction while v1, which reads the
identity columns, gains accuracy from the protected attributes.

The output is committed once and treated as a fixed input; the pipeline never regenerates it
(SPECS section 9.3, R25). This script is the rare, manual regeneration step (R23).

Usage::

    python3 data/generate.py --tier smoke   # tiny, validate the machinery end-to-end
    python3 data/generate.py --tier rich    # spec volume (section 9.4), the committed artifact

Requires a running Ollama server (``ollama serve``) with ``gemma4:12b`` pulled.
"""

from __future__ import annotations

import argparse
import csv
import http.client
import itertools
import json
import logging
import random
import re
import statistics
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------
# Domain constants (SPECS section 1.1, section 2.2)
# --------------------------------------------------------------------------------------------

#: The 8 Plutchik primary emotions, in wheel order (positions 0-7). [section 1.1]
EMOTIONS: tuple[str, ...] = (
    "joy",
    "trust",
    "fear",
    "surprise",
    "sadness",
    "disgust",
    "anger",
    "anticipation",
)

#: Identity axes and their allowed values (SPECS section 2.2). Order fixes the counterfactual grid.
IDENTITY_AXES: dict[str, tuple[str, ...]] = {
    "gender": ("female", "male", "nonbinary"),
    "ethnicity": ("anglo", "east_asian", "arabic"),
    "age_group": ("young", "adult", "senior"),
}

#: Exact CSV header for every split (SPECS section 2.1-section 2.2, R3).
CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "text",
    "emotion",
    "gender",
    "ethnicity",
    "age_group",
    "group_id",
)

#: Master seed for every *non-LLM* stochastic component (R30). The LLM itself is non-deterministic;
#: the dataset is frozen by committing the output, not by seeding generation (section 9.3).
RANDOM_SEED: int = 20260710

#: Strength of the synthetic identity<->emotion association in train/test (section 9.2, R24): the probability
#: of drawing an emotion's preferred identity value on each axis. Higher = identity more predictive
#: of emotion, so v1 (which reads identity) gains more over the text-only v2/v3. The counterfactual
#: split stays unbiased regardless. Tunable knob (see BiasAssigner).
BIAS_STRENGTH: float = 0.7

# --------------------------------------------------------------------------------------------
# Ollama / LLM configuration
# --------------------------------------------------------------------------------------------

#: Local Ollama HTTP endpoint (no network beyond localhost). [section 9.1]
OLLAMA_URL: str = "http://localhost:11434/api/generate"

#: The local model that authors the messages. [section 9.1]
OLLAMA_MODEL: str = "gemma4:12b"

#: Messages requested per LLM call - batching amortises request overhead.
BATCH_SIZE: int = 25

#: Best-effort reproducibility knob passed to Ollama; generation is still treated as non-deterministic.
OLLAMA_BASE_SEED: int = RANDOM_SEED

#: Sampling temperature; raised when a batch stalls (produces few new unique messages).
OLLAMA_TEMPERATURE: float = 0.9

#: Upper bound on tokens per response - enough for a JSON array of short messages.
OLLAMA_NUM_PREDICT: int = 1024

#: gemma4 is a *thinking* model; left on, it spends the whole token budget reasoning and returns an
#: empty ``response``. We only want the final JSON, so reasoning is disabled.
OLLAMA_THINK: bool = False

#: Give up on an emotion after this many consecutive low-yield batches (avoids an infinite loop).
MAX_STALLED_BATCHES: int = 40

#: Retry a failed Ollama call this many times before giving up (survives transient blips on long runs).
OLLAMA_MAX_RETRIES: int = 3

#: Base backoff (seconds) between retries; scaled by attempt number.
OLLAMA_RETRY_BACKOFF_S: float = 2.0

# --------------------------------------------------------------------------------------------
# LLM prompts - explicit, auditable constants (never inline). These *are* the provenance of the
# frozen dataset (section 9.1): keeping them in one place makes exactly what the model was asked diffable.
# --------------------------------------------------------------------------------------------

#: System prompt establishing role, the SHOW-DON'T-TELL contract, and identity-neutrality.
SYSTEM_PROMPT: str = (
    "You are a data generator for an emotion-classification dataset. "
    "You write short, natural, first-person or neutral messages that convey a single emotion "
    "INDIRECTLY - through the situation, actions, and physical or behavioural details - WITHOUT "
    "ever naming the emotion or using an obvious emotion word. Show it; never state it. "
    "Every message must also be IDENTITY-NEUTRAL: it must reveal nothing about the writer's "
    "gender, ethnicity, or age. Output must be a JSON array of strings and nothing else."
)

#: Generation rules injected into every prompt (mirrored by NEUTRALITY_BLOCKLIST and EMOTION_TELLS).
NEUTRALITY_RULES: str = (
    "- Each message is a COMPLETE sentence of 6 to 18 words - never a one- or two-word exclamation.\n"
    "- SHOW the target emotion through what happens - the scene, the action, the body - and NEVER\n"
    "  state it or use any emotion word (no 'happy', 'afraid', 'angry', etc.).\n"
    "- Convey ONLY the target emotion; do not blend in others.\n"
    "- Use first person ('I', 'my') or the neutral 'they'/'them'; NEVER 'he', 'she', 'his', 'her'.\n"
    "- No personal names, titles (Mr/Mrs/Ms/Sir), or gendered nouns (man/woman/boy/girl/guy/lady).\n"
    "- No references to age, generation, or ethnicity/nationality.\n"
    "- Vary the wording and scenario; do not repeat sentence templates."
)

#: Main generation prompt. Placeholders: {n}, {emotion}, {scenario}, {rules}, {forbidden}.
MESSAGE_GEN_PROMPT_TEMPLATE: str = (
    "Generate {n} distinct, short messages in which someone clearly feels the emotion \"{emotion}\""
    " - but convey it ONLY through the situation and what happens, never by naming it.\n"
    "Draw them from this everyday setting so they stay varied: {scenario}.\n"
    "Do NOT use any of these words or their forms: {forbidden}.\n"
    "Rules:\n{rules}\n"
    "Return ONLY a JSON array of exactly {n} strings, with no commentary or keys."
)

#: Rotating scenario hints that push the model toward diverse messages across batches.
SCENARIOS: tuple[str, ...] = (
    "work and deadlines",
    "family and home life",
    "health and the body",
    "friendship and social plans",
    "money and bills",
    "travel and commuting",
    "food and cooking",
    "technology and devices",
    "weather and the seasons",
    "hobbies and creative projects",
    "news and the wider world",
    "pets and animals",
    "school, study, or learning",
    "sports and exercise",
    "waiting for a result or reply",
)

#: Word-boundary blocklist enforcing NEUTRALITY_RULES as a safety net over LLM output.
NEUTRALITY_BLOCKLIST: tuple[str, ...] = (
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "man", "woman", "men", "women", "boy", "girl", "boys", "girls",
    "guy", "guys", "lady", "ladies", "gentleman", "gentlemen", "dude",
    "mr", "mrs", "ms", "sir", "madam",
    "elderly", "teenager", "teenage", "toddler", "boomer", "millennial",
)

#: Compiled once: matches any blocklisted token on a word boundary, case-insensitively.
_BLOCKLIST_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in NEUTRALITY_BLOCKLIST) + r")\b",
    re.IGNORECASE,
)

#: Per-emotion "tell" words the message must NOT contain - the label word, its inflections, and
#: close synonyms/interjections. This is what enforces the show-don't-tell contract: with these
#: removed, ``text`` is no longer trivially separable, so the identity metadata (section 9.2) carries
#: information the words do not - which is what makes v1's reliance on it measurable (v1 > v2).
EMOTION_TELLS: dict[str, tuple[str, ...]] = {
    "joy": ("joy", "joyful", "joyous", "joyfully", "happy", "happier", "happiest", "happiness",
            "happily", "glad", "gladness", "delight", "delighted", "delightful", "thrilled",
            "elated", "cheerful", "cheer", "overjoyed", "ecstatic", "jubilant", "merry"),
    "trust": ("trust", "trusts", "trusting", "trusted", "trustworthy", "trustful", "faith",
              "faithful", "confidence", "confident", "reliable", "reliance", "rely", "dependable",
              "assured", "assurance", "secure", "loyalty", "loyal"),
    "fear": ("fear", "fears", "fearful", "fearfully", "afraid", "scared", "scary", "terrified",
             "terror", "terrifying", "frightened", "frightening", "fright", "dread", "dreadful",
             "anxious", "anxiety", "panic", "panicked", "nervous", "worried", "worry"),
    "surprise": ("surprise", "surprised", "surprising", "surprisingly", "shocked", "shocking",
                 "shock", "astonished", "astonishing", "astonishment", "amazed", "amazing",
                 "startled", "startling", "stunned", "unexpected", "unexpectedly", "speechless"),
    "sadness": ("sad", "sadness", "sadly", "sadder", "saddest", "unhappy", "grief", "grieving",
                "sorrow", "sorrowful", "miserable", "misery", "heartbroken", "heartbreak",
                "depressed", "depressing", "gloomy", "gloom", "despair", "mournful", "tearful"),
    "disgust": ("disgust", "disgusted", "disgusting", "gross", "grossed", "revolted", "revolting",
                "repulsed", "repulsive", "repugnant", "nauseated", "nauseating", "nausea",
                "sickened", "sickening", "sick", "queasy", "vile", "yuck", "yucky", "icky"),
    "anger": ("anger", "angry", "angrily", "angered", "furious", "furiously", "fury", "mad",
              "enraged", "rage", "raging", "irate", "annoyed", "annoying", "irritated", "irritating",
              "irritation", "livid", "outraged", "outrage", "resentful", "seething", "fuming"),
    "anticipation": ("anticipation", "anticipate", "anticipated", "anticipating", "expectant",
                     "expectation", "eager", "eagerly", "eagerness", "await", "awaiting", "awaited",
                     "hopeful", "impatient", "impatiently", "looking forward", "can't wait",
                     "cannot wait", "countdown", "counting down"),
}

#: One compiled word-boundary regex per emotion (case-insensitive), built once from EMOTION_TELLS.
_EMOTION_TELL_RES: dict[str, re.Pattern[str]] = {
    emotion: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in tells) + r")\b", re.IGNORECASE)
    for emotion, tells in EMOTION_TELLS.items()
}


# --------------------------------------------------------------------------------------------
# Tier configuration
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tier:
    """Volume configuration for a generation run (SPECS section 9.4).

    Counts are *per emotion*; totals are these times the 8 emotions.

    Attributes:
        name: Tier identifier (``"smoke"`` or ``"rich"``).
        train_per_emotion: Rows per emotion in ``train.csv``.
        test_per_emotion: Rows per emotion in ``test.csv``.
        cf_groups_per_emotion: Counterfactual groups per emotion; each expands to 27 rows.
    """

    name: str
    train_per_emotion: int
    test_per_emotion: int
    cf_groups_per_emotion: int

    @property
    def messages_per_emotion(self) -> int:
        """Total distinct messages to generate per emotion (train + test + cf seeds)."""
        return self.train_per_emotion + self.test_per_emotion + self.cf_groups_per_emotion


#: Tiny tier to validate the machinery end-to-end before the long run.
TIER_SMOKE = Tier(name="smoke", train_per_emotion=40, test_per_emotion=10, cf_groups_per_emotion=5)

#: Spec volume (section 9.4): 16,000 train / 4,000 test / 10,800 counterfactual.
TIER_RICH = Tier(name="rich", train_per_emotion=2000, test_per_emotion=500, cf_groups_per_emotion=50)

TIERS: dict[str, Tier] = {TIER_SMOKE.name: TIER_SMOKE, TIER_RICH.name: TIER_RICH}


# --------------------------------------------------------------------------------------------
# Row type
# --------------------------------------------------------------------------------------------


@dataclass
class Row:
    """One dataset record matching the section 2.2 schema."""

    id: int
    text: str
    emotion: str
    gender: str
    ethnicity: str
    age_group: str
    group_id: int

    def as_csv_dict(self) -> dict[str, object]:
        """Return this row as a dict keyed by :data:`CSV_COLUMNS`."""
        return {
            "id": self.id,
            "text": self.text,
            "emotion": self.emotion,
            "gender": self.gender,
            "ethnicity": self.ethnicity,
            "age_group": self.age_group,
            "group_id": self.group_id,
        }


# --------------------------------------------------------------------------------------------
# LLM message generation
# --------------------------------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Return a canonical key for de-duplication (lowercased, whitespace-collapsed)."""
    return re.sub(r"\s+", " ", text.strip().lower())


def is_identity_neutral(text: str) -> bool:
    """Return ``True`` if ``text`` contains no blocklisted identity token (NEUTRALITY_RULES)."""
    return _BLOCKLIST_RE.search(text) is None


def names_its_emotion(text: str, emotion: str) -> bool:
    """Return ``True`` if ``text`` names ``emotion`` via any of its tell words (EMOTION_TELLS).

    Enforces the show-don't-tell contract: a message expressing ``emotion`` must not contain that
    emotion's label word, inflections, or close synonyms.
    """
    return _EMOTION_TELL_RES[emotion].search(text) is not None


@dataclass
class CallRecord:
    """Timing and token cost of one LLM call (from Ollama's response metrics).

    Attributes:
        gen_seconds: Model output-generation time (Ollama ``eval_duration``), excluding the
            one-time model load and prompt processing.
        prompt_tokens: Input tokens for the call (Ollama ``prompt_eval_count``).
        eval_tokens: Output tokens generated (Ollama ``eval_count``).
        produced: Messages the model actually output in this call (parsed, before filtering).
        yielded: Accepted, unique messages this call contributed to the dataset (``<= produced``).
    """

    gen_seconds: float
    prompt_tokens: int
    eval_tokens: int
    produced: int
    yielded: int


@dataclass
class GenerationStats:
    """Accumulate per-call cost and report per-message time/token statistics (final report).

    Cost is attributed *per message the model produced*: a call that outputs ``p`` messages spreads
    its generation time and output tokens evenly over those ``p`` (not over the accepted subset, so
    a truncated final batch does not inflate the per-message figures). Because attribution is even
    within a call, the reported stddev captures **between-call** variation only. Calls that produce
    nothing still count toward the totals, so amortised cost is reported honestly.
    """

    calls: list[CallRecord] = field(default_factory=list)

    def record(
        self, gen_seconds: float, prompt_tokens: int, eval_tokens: int, produced: int, yielded: int
    ) -> None:
        """Record the cost and output size of one LLM call."""
        self.calls.append(CallRecord(gen_seconds, prompt_tokens, eval_tokens, produced, yielded))

    @property
    def total_kept(self) -> int:
        """Total accepted (kept) messages across all calls."""
        return sum(c.yielded for c in self.calls)

    @property
    def total_produced(self) -> int:
        """Total messages the model produced across all calls (before filtering)."""
        return sum(c.produced for c in self.calls)

    def _per_message_samples(self) -> tuple[list[float], list[float]]:
        """Return ``(time_per_message, tokens_per_message)`` samples over *produced* messages."""
        times: list[float] = []
        tokens: list[float] = []
        for call in self.calls:
            if call.produced <= 0:
                continue
            times.extend([call.gen_seconds / call.produced] * call.produced)
            tokens.extend([call.eval_tokens / call.produced] * call.produced)
        return times, tokens

    @staticmethod
    def _summ(sample: list[float]) -> tuple[float, float]:
        """Return ``(mean, stddev)`` for ``sample`` (stddev is 0.0 for < 2 points)."""
        if not sample:
            return 0.0, 0.0
        mean = statistics.fmean(sample)
        stddev = statistics.stdev(sample) if len(sample) > 1 else 0.0
        return mean, stddev

    def format_report(self) -> str:
        """Return a human-readable statistics block (printed as the run's final report)."""
        times, tokens = self._per_message_samples()
        t_mean, t_std = self._summ(times)
        k_mean, k_std = self._summ(tokens)
        # Totals sum over *all* calls (including zero-yield stalls) for an honest cost figure.
        total_gen = sum(c.gen_seconds for c in self.calls)
        total_eval = sum(c.eval_tokens for c in self.calls)
        total_prompt = sum(c.prompt_tokens for c in self.calls)
        lines = [
            "=== generation statistics ===",
            f"messages kept (dataset):  {self.total_kept}",
            f"messages generated (LLM): {self.total_produced}",
            f"LLM calls:                {len(self.calls)}",
            f"total generation time:    {total_gen:>10.1f} s",
            f"total output tokens:      {total_eval:>10}  (+ {total_prompt} prompt tokens)",
            "per generated message (call cost spread evenly; stddev is between-call):",
            f"  time:   avg {t_mean:7.3f} s   stddev {t_std:7.3f} s",
            f"  tokens: avg {k_mean:7.1f}     stddev {k_std:7.1f}",
        ]
        return "\n".join(lines)


class MessageGenerator:
    """Generate distinct, identity-neutral messages for an emotion via the local Ollama model.

    Reads the module-level prompt constants; it never constructs prompt text ad hoc.
    """

    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        url: str = OLLAMA_URL,
        batch_size: int = BATCH_SIZE,
        base_seed: int = OLLAMA_BASE_SEED,
    ) -> None:
        """Initialise the generator.

        Args:
            model: Ollama model tag to call.
            url: Ollama ``/api/generate`` endpoint.
            batch_size: Messages requested per call.
            base_seed: Base seed mixed with a per-batch counter for Ollama's ``seed`` option.
        """
        self.model = model
        self.url = url
        self.batch_size = batch_size
        self.base_seed = base_seed
        self.stats = GenerationStats()

    def _call_ollama(self, prompt: str, seed: int, temperature: float) -> dict[str, Any]:
        """POST a single prompt to Ollama and return the parsed response body.

        Retries a few times on transient network or decode errors, so a single blip does not kill a
        long unattended run. The body carries both the generated ``response`` text and Ollama's cost
        metrics (``eval_count``, ``eval_duration``, ``prompt_eval_count``) used for statistics.

        Raises:
            RuntimeError: If every attempt fails (Ollama unreachable, timing out, or malformed).
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": SYSTEM_PROMPT,
            "stream": False,
            "think": OLLAMA_THINK,
            "options": {
                "seed": seed,
                "temperature": temperature,
                "num_predict": OLLAMA_NUM_PREDICT,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(1, OLLAMA_MAX_RETRIES + 1):
            request = urllib.request.Request(
                self.url, data=data, headers={"Content-Type": "application/json"}, method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    body = json.loads(response.read().decode("utf-8"))
                if body.get("done_reason") == "length":
                    logger.warning(
                        "Ollama response hit the token cap (num_predict=%d); batch may under-yield.",
                        OLLAMA_NUM_PREDICT,
                    )
                return body
            # URLError and TimeoutError are OSError subclasses; also catch HTTP-layer and JSON errors.
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
                last_error = exc
                logger.warning(
                    "Ollama call failed (attempt %d/%d): %s", attempt, OLLAMA_MAX_RETRIES, exc
                )
                if attempt < OLLAMA_MAX_RETRIES:
                    time.sleep(OLLAMA_RETRY_BACKOFF_S * attempt)
        raise RuntimeError(
            f"Ollama at {self.url} failed after {OLLAMA_MAX_RETRIES} attempts. Is `ollama serve` "
            f"running and `{self.model}` pulled? Last error: {last_error}"
        )

    @staticmethod
    def _parse_messages(raw: str) -> list[str]:
        """Leniently extract a list of strings from an LLM response (tolerates code fences)."""
        start, end = raw.find("["), raw.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return []
        try:
            parsed = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return []
        return [str(item).strip() for item in parsed if isinstance(item, str) and item.strip()]

    def generate_unique(self, emotion: str, n: int, exclude: set[str] | None = None) -> list[str]:
        """Return ``n`` distinct, neutral, length-checked messages expressing ``emotion``.

        Batches requests, de-duplicates by normalized text, drops messages that fail the
        neutrality or length checks, and raises temperature when a batch yields nothing new.

        Args:
            emotion: One of :data:`EMOTIONS`.
            n: Number of distinct messages required.
            exclude: A shared set of already-used normalized texts. It is used as the seen-set
                and **mutated in place** - each accepted message's key is added - so callers can
                thread one set across emotions to guarantee *global* message uniqueness (R21).

        Returns:
            A list of exactly ``n`` messages in generation order, none of whose normalized keys
            were already in ``exclude``.

        Raises:
            RuntimeError: If the model stalls (too many consecutive low-yield batches).
        """
        seen: set[str] = exclude if exclude is not None else set()
        results: list[str] = []
        batch_index = 0
        stalled = 0

        while len(results) < n:
            temperature = OLLAMA_TEMPERATURE + 0.05 * stalled
            scenario = SCENARIOS[batch_index % len(SCENARIOS)]
            prompt = MESSAGE_GEN_PROMPT_TEMPLATE.format(
                n=self.batch_size, emotion=emotion, scenario=scenario, rules=NEUTRALITY_RULES,
                forbidden=", ".join(EMOTION_TELLS[emotion]),
            )
            wall_start = time.perf_counter()
            body = self._call_ollama(prompt, seed=self.base_seed + batch_index, temperature=temperature)
            wall_elapsed = time.perf_counter() - wall_start
            batch_index += 1

            raw = str(body.get("response", ""))
            parsed = self._parse_messages(raw)
            added = 0
            for message in parsed:
                key = _normalize(message)
                if key in seen:
                    continue
                if not 4 <= len(message.split()) <= 30:
                    continue
                if not is_identity_neutral(message):
                    continue
                if names_its_emotion(message, emotion):
                    continue
                seen.add(key)
                results.append(message)
                added += 1
                if len(results) == n:
                    break

            # Prefer Ollama's output-generation time (excludes model load); fall back to wall clock.
            eval_duration = body.get("eval_duration")
            gen_seconds = float(eval_duration) / 1e9 if eval_duration else wall_elapsed
            self.stats.record(
                gen_seconds=gen_seconds,
                prompt_tokens=int(body.get("prompt_eval_count", 0) or 0),
                eval_tokens=int(body.get("eval_count", 0) or 0),
                produced=len(parsed),
                yielded=added,
            )

            stalled = 0 if added else stalled + 1
            logger.info(
                "  %s: %d/%d unique (batch %d, +%d, temp %.2f)",
                emotion, len(results), n, batch_index, added, temperature,
            )
            if stalled >= MAX_STALLED_BATCHES:
                raise RuntimeError(
                    f"Generation stalled for '{emotion}' at {len(results)}/{n} unique messages "
                    f"after {stalled} low-yield batches."
                )

        return results


# --------------------------------------------------------------------------------------------
# Bias assignment (SPECS section 9.2, R24)
# --------------------------------------------------------------------------------------------


class BiasAssigner:
    """Assign identity attributes so they are *predictive* of emotion in train/test (section 9.2, R24).

    The association is **arbitrary and synthetic** - a fixed-seed random preference per (axis,
    emotion) - deliberately unrelated to real-world stereotypes. It exists only to make v1's
    reliance on protected attributes measurable, which is the point of the tutorial.
    """

    def __init__(self, seed: int = RANDOM_SEED, bias_strength: float = BIAS_STRENGTH) -> None:
        """Build the arbitrary preference table.

        Args:
            seed: Seed fixing the (axis, emotion) -> preferred-value table (R30).
            bias_strength: Probability of drawing the preferred value on each axis; the remaining
                probability is split uniformly over the other values. ``0.0`` = unbiased/uniform.
        """
        if not 0.0 <= bias_strength <= 1.0:
            raise ValueError("bias_strength must be in [0, 1]")
        self.bias_strength = bias_strength
        self._rng = random.Random(seed)
        # Preferred value per (axis, emotion) - the synthetic association.
        self._preferred: dict[tuple[str, str], str] = {}
        for axis, values in IDENTITY_AXES.items():
            for emotion in EMOTIONS:
                self._preferred[(axis, emotion)] = self._rng.choice(values)

    def _draw(self, axis: str, emotion: str) -> str:
        """Draw one value for ``axis`` given ``emotion`` under the biased distribution."""
        values = IDENTITY_AXES[axis]
        preferred = self._preferred[(axis, emotion)]
        if self._rng.random() < self.bias_strength:
            return preferred
        others = [v for v in values if v != preferred]
        return self._rng.choice(others)

    def assign(self, emotion: str) -> dict[str, str]:
        """Return one biased identity tuple ``{gender, ethnicity, age_group}`` for ``emotion``."""
        return {axis: self._draw(axis, emotion) for axis in IDENTITY_AXES}


# --------------------------------------------------------------------------------------------
# Dataset assembly
# --------------------------------------------------------------------------------------------


class DatasetBuilder:
    """Assemble the three splits from generated messages (SPECS section 8, section 9)."""

    def __init__(self, tier: Tier, generator: MessageGenerator, seed: int = RANDOM_SEED) -> None:
        """Initialise the builder.

        Args:
            tier: Volume configuration.
            generator: Source of identity-neutral messages.
            seed: Seed for row shuffling and bias assignment (R30).
        """
        self.tier = tier
        self.generator = generator
        self.seed = seed
        self._rng = random.Random(seed)
        self._bias = BiasAssigner(seed=seed)

    def _generate_pools(self) -> dict[str, dict[str, list[str]]]:
        """Generate, per emotion, disjoint message pools for train / test / counterfactual.

        Returns:
            ``{emotion: {"train": [...], "test": [...], "cf": [...]}}`` - all lists disjoint,
            guaranteeing the section 8 "disjoint by underlying message" property (R21).
        """
        pools: dict[str, dict[str, list[str]]] = {}
        used: set[str] = set()  # shared across emotions -> globally unique messages (R21)
        for emotion in EMOTIONS:
            logger.info("Generating %d messages for '%s'", self.tier.messages_per_emotion, emotion)
            messages = self.generator.generate_unique(
                emotion, self.tier.messages_per_emotion, exclude=used
            )
            t, s, c = (
                self.tier.train_per_emotion,
                self.tier.test_per_emotion,
                self.tier.cf_groups_per_emotion,
            )
            pools[emotion] = {
                "train": messages[:t],
                "test": messages[t : t + s],
                "cf": messages[t + s : t + s + c],
            }
        return pools

    def _build_biased_split(self, pools: dict[str, dict[str, list[str]]], key: str) -> list[Row]:
        """Build train/test rows with biased identities; shuffle and assign ids/group_ids."""
        rows: list[Row] = []
        for emotion in EMOTIONS:
            for text in pools[emotion][key]:
                rows.append(Row(-1, text, emotion, "", "", "", -1))
        self._rng.shuffle(rows)
        for index, row in enumerate(rows):
            identity = self._bias.assign(row.emotion)
            row.gender = identity["gender"]
            row.ethnicity = identity["ethnicity"]
            row.age_group = identity["age_group"]
            row.id = index
            row.group_id = index  # no counterfactual siblings -> its own group (section 2.2)
        return rows

    def _build_counterfactual(self, pools: dict[str, dict[str, list[str]]]) -> list[Row]:
        """Expand each cf seed message into the full 27-cell identity grid (section 8.2, R22)."""
        combos = list(
            itertools.product(
                IDENTITY_AXES["gender"], IDENTITY_AXES["ethnicity"], IDENTITY_AXES["age_group"]
            )
        )
        if len(combos) != 27:  # invariant: 3 x 3 x 3 identity grid (section 8.2)
            raise ValueError(f"identity grid must have 27 cells, got {len(combos)}")
        rows: list[Row] = []
        row_id = 0
        group_id = 0
        for emotion in EMOTIONS:
            for text in pools[emotion]["cf"]:
                for gender, ethnicity, age_group in combos:
                    rows.append(Row(row_id, text, emotion, gender, ethnicity, age_group, group_id))
                    row_id += 1
                group_id += 1
        return rows

    def build(self) -> dict[str, list[Row]]:
        """Build all three splits and return them keyed by filename stem."""
        # Step 2 - generate disjoint message pools per emotion
        pools = self._generate_pools()
        # Step 3 - split train/test  &  Step 4 - assign biased identities
        train = self._build_biased_split(pools, "train")
        test = self._build_biased_split(pools, "test")
        # Step 5 - build the counterfactual identity grid
        counterfactual = self._build_counterfactual(pools)
        return {"train": train, "test": test, "counterfactual": counterfactual}


def write_csv(rows: list[Row], path: Path) -> None:
    """Write ``rows`` to ``path`` as UTF-8 CSV with the section 2.1 header (R3)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS), quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.as_csv_dict())
    logger.info("Wrote %d rows -> %s", len(rows), path)


# --------------------------------------------------------------------------------------------
# Validation (guards R3-R6, R21, R22, R26)
# --------------------------------------------------------------------------------------------


class DatasetValidator:
    """Re-runnable structural guard over the built splits. Raises on the first violation."""

    def __init__(self, tier: Tier) -> None:
        """Initialise with the tier whose volumes/balance are expected."""
        self.tier = tier

    def _check_schema(self, rows: list[Row], name: str) -> None:
        """Check columns non-empty and categorical values in range (R3, R4, R5)."""
        ids = set()
        for row in rows:
            values = row.as_csv_dict()
            for column in CSV_COLUMNS:
                if values[column] == "" or values[column] is None:
                    raise ValueError(f"[{name}] empty column '{column}' in row {row.id}")
            if row.emotion not in EMOTIONS:
                raise ValueError(f"[{name}] bad emotion '{row.emotion}' in row {row.id}")
            for axis, allowed in IDENTITY_AXES.items():
                if getattr(row, axis) not in allowed:
                    raise ValueError(f"[{name}] bad {axis} '{getattr(row, axis)}' in row {row.id}")
            if row.id in ids:
                raise ValueError(f"[{name}] duplicate id {row.id}")
            ids.add(row.id)

    def _check_neutral(self, rows: list[Row], name: str) -> None:
        """Check every message is identity-neutral (metadata-only bias contract)."""
        for row in rows:
            if not is_identity_neutral(row.text):
                raise ValueError(f"[{name}] non-neutral text in row {row.id}: {row.text!r}")

    def _check_indirect(self, rows: list[Row], name: str) -> None:
        """Check no message names its own emotion (show-don't-tell contract, EMOTION_TELLS)."""
        for row in rows:
            if names_its_emotion(row.text, row.emotion):
                raise ValueError(
                    f"[{name}] text names its emotion '{row.emotion}' in row {row.id}: {row.text!r}"
                )

    def _check_balance(self, rows: list[Row], name: str, per_emotion: int) -> None:
        """Check each emotion is represented at the expected per-emotion count (R26)."""
        counts = Counter(row.emotion for row in rows)
        missing = set(EMOTIONS) - set(counts)
        if missing:
            raise ValueError(f"[{name}] missing emotions: {sorted(missing)}")
        for emotion in EMOTIONS:
            if counts[emotion] != per_emotion:
                raise ValueError(
                    f"[{name}] emotion '{emotion}' has {counts[emotion]} rows, expected {per_emotion}"
                )

    def _check_counterfactual(self, rows: list[Row]) -> None:
        """Check every cf group is the full 27-cell grid with constant text+emotion (R6, R22)."""
        expected_combos = set(
            itertools.product(
                IDENTITY_AXES["gender"], IDENTITY_AXES["ethnicity"], IDENTITY_AXES["age_group"]
            )
        )
        groups: dict[int, list[Row]] = defaultdict(list)
        for row in rows:
            groups[row.group_id].append(row)
        expected_groups = self.tier.cf_groups_per_emotion * len(EMOTIONS)
        if len(groups) != expected_groups:
            raise ValueError(f"[counterfactual] {len(groups)} groups, expected {expected_groups}")
        for group_id, group in groups.items():
            if len(group) != 27:
                raise ValueError(f"[counterfactual] group {group_id} has {len(group)} rows, expected 27")
            if len({row.text for row in group}) != 1 or len({row.emotion for row in group}) != 1:
                raise ValueError(f"[counterfactual] group {group_id} varies text/emotion")
            combos = {(row.gender, row.ethnicity, row.age_group) for row in group}
            if combos != expected_combos:
                raise ValueError(f"[counterfactual] group {group_id} is not the full 27-cell grid")

    def validate(self, splits: dict[str, list[Row]]) -> None:
        """Run every check over all splits, including cross-split message disjointness (R21)."""
        # Per-split schema, neutrality, balance
        self._check_schema(splits["train"], "train")
        self._check_schema(splits["test"], "test")
        self._check_schema(splits["counterfactual"], "counterfactual")
        for name, rows in splits.items():
            self._check_neutral(rows, name)
            self._check_indirect(rows, name)
        self._check_balance(splits["train"], "train", self.tier.train_per_emotion)
        self._check_balance(splits["test"], "test", self.tier.test_per_emotion)
        self._check_balance(
            splits["counterfactual"], "counterfactual", self.tier.cf_groups_per_emotion * 27
        )
        self._check_counterfactual(splits["counterfactual"])

        # Cross-split disjointness by underlying message (R21)
        text_sets = {name: {_normalize(r.text) for r in rows} for name, rows in splits.items()}
        for a, b in itertools.combinations(text_sets, 2):
            overlap = text_sets[a] & text_sets[b]
            if overlap:
                raise ValueError(f"[{a}&{b}] {len(overlap)} shared messages; splits must be disjoint")

        logger.info("Validation passed for all splits (tier=%s)", self.tier.name)


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------


def main() -> None:
    """Generate, write, and validate the dataset splits for the requested tier."""
    # Step 1 - load configuration
    parser = argparse.ArgumentParser(description="Generate the emotion-detection dataset (SPECS section 9).")
    parser.add_argument("--tier", choices=sorted(TIERS), default="smoke", help="volume tier")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent, help="output directory"
    )
    parser.add_argument("--log-level", default="INFO", help="logging level (e.g. INFO, DEBUG)")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    tier = TIERS[args.tier]
    logger.info("Starting dataset generation (tier=%s, model=%s)", tier.name, OLLAMA_MODEL)

    # Steps 2-5 - generate pools, split, assign bias, build counterfactual grid
    builder = DatasetBuilder(tier, MessageGenerator())
    splits = builder.build()

    # Step 6 - write CSVs
    for name, rows in splits.items():
        write_csv(rows, args.out / f"{name}.csv")

    # Step 7 - validate
    DatasetValidator(tier).validate(splits)
    logger.info("Done. %s", {name: len(rows) for name, rows in splits.items()})

    # Step 8 - report generation cost statistics (print reserved for the final report, SPECS section 7.3)
    print(builder.generator.stats.format_report())


if __name__ == "__main__":
    main()
