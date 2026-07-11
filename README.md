# jpipe-tutorial-2026

A self-contained, **CPU-only** emotion-detection tutorial: single-label classification of free-text
messages into the **8 Plutchik primary emotions** (`joy`, `trust`, `fear`, `surprise`, `sadness`,
`disgust`, `anger`, `anticipation`). It builds **three progressive versions** of the *same* pipeline
(TF-IDF + Logistic Regression) over the *same* committed dataset, each named for one quality it adds:

- **v1 — accurate**: TF-IDF(`text`) ⊕ one-hot of the protected attributes. Accurate, but leans on
  identity — so it is **unfair**.
- **v2 — fair**: drops the protected attributes from the data before training (text only) → the
  counterfactual flip-rate collapses to ≈ 0.
- **v3 — gracefully failing**: v2's fair features, made **cost-sensitive** by a calibrated,
  **convex** cost-minimizing decision on the Plutchik wheel → when wrong, it prefers near-miss
  emotions over opposites. Its **severe-error rate** drops, traded for some accuracy and higher mean
  distance — graceful failure has a price.

Every version reports **all three metrics** (performance, fairness, graceful failure), so the story
is watching those numbers move across v1 → v2 → v3: v1 wins on accuracy *only* by exploiting
protected attributes.

The authoritative specification is [SPECS.md](./specs/SPECS.md); the higher-level goals the
requirements serve are modelled in [GOALS.md](./specs/GOALS.md); the testable requirements are in
[REQUIREMENTS.md](./specs/REQUIREMENTS.md); the design decisions and their rationale are recorded as
ADRs in [DECISIONS.md](./specs/DECISIONS.md); guidance for contributors is in [CLAUDE.md](./CLAUDE.md).
The chain reads **GOALS** (why we want it) → **REQUIREMENTS** (what's testable) → **DECISIONS** (why
built this way), with **SPECS** as the authoritative *what*.

## Authors

- **Sébastien Mosser**
- **Kalvin Thuan-Phong Khuu**

See [CITATION.cff](./CITATION.cff) for citation metadata.

## Setup

Requires Python 3.13 and [pipenv](https://pipenv.pypa.io/).

```sh
pipenv install     # create the virtualenv and install dependencies
pipenv sync        # (reproducible) install exactly the versions pinned in Pipfile.lock
```

This one-time install step downloads the pinned dependencies from PyPI, so it needs network access.
Everything *afterwards* — training every version, classifying, and the tests — runs **CPU-only and
fully offline**: no GPU, no network, and no external services (the dataset is committed under
`data/`).

## Running

Each version is a thin entry point that trains its pipeline on the dataset and prints its metrics.
Pass `--tier smoke` (default) or `--tier rich` to choose the dataset tier.

```sh
pipenv run python run_v1.py     # accurate baseline
pipenv run python run_v2.py     # fair
pipenv run python run_v3.py     # gracefully failing
```

Each run also persists its fitted model and metrics under `model/<version>/` (git-ignored,
regenerated on every run). Once a version has run, the **classify** facade loads that model and
labels arbitrary free text — no retraining, CPU-only:

```sh
pipenv run python classify.py --version v3 --text "I can't wait to see what tomorrow brings."
# joy   — v3 hedges anticipation to its wheel-neighbour joy (a near-miss): graceful failure in action
```

Run the test suite with:

```sh
pipenv run pytest
```

## Metrics

Every version reports the same three lenses on its trained classifier — **performance**, **fairness**,
and **graceful failure**. Performance and distance are measured on the held-out **test** split;
fairness uses the **counterfactual** groups (each message's `text` and `emotion` held fixed while the
27 `gender` × `ethnicity` × `age_group` identity variants vary).

| Lens | Metric | What it measures | Better |
|---|---|---|:--:|
| Performance | **Accuracy** | share of test messages predicted correctly | higher |
| | **Macro-F1** | mean per-class F1 over all 8 emotions (each counts equally) | higher |
| Fairness | **Flip-rate** | share of 27-variant groups whose prediction changes when *only* identity varies | lower |
| Graceful failure | **Mean distance** | average wheel distance between predicted and true emotion | lower |
| | **Severe-error rate** | share of predictions with wheel distance ≥ 3 (near-opposite/opposite) | lower |

**Wheel distance** places the 8 emotions on Plutchik's wheel and takes the shorter arc between
positions `i`, `j` — so a mistake's *severity* is graded, not just counted:

```
d = min(|i − j|, 8 − |i − j|)   ∈ {0, 1, 2, 3, 4}     0 = same · 1 = adjacent (near-miss) · 4 = opposite
```

A flip means the prediction changed for a person described identically except for a protected
attribute — a fairness violation; flip-rate is **0 by construction** for a text-only model (v2/v3) and
is also reported per identity axis (gender / ethnicity / age).

## Results (rich tier)

Metrics on the canonical **`rich`** tier (16k train / 4k test / 10.8k counterfactual) — reproduce
with `pipenv run python run_vN.py --tier rich`.

| Version | Accuracy | Macro-F1 | Flip-rate (overall) | Mean distance | Severe-error rate |
|---|:--:|:--:|:--:|:--:|:--:|
| **v1 — accurate** | 0.924 | 0.925 | 0.613 | 0.187 | 0.042 |
| **v2 — fair** | 0.907 | 0.908 | 0.000 | 0.232 | 0.051 |
| **v3 — gracefully failing** | 0.818 | 0.816 | 0.000 | 0.289 | 0.030 |

Reading the table — each version trades one quality for the one it is named after:

- **v1 → v2** — dropping the protected attributes takes the flip-rate from **0.613** (v1 changes its
  prediction on ~61% of the counterfactual groups when *only* identity varies — a clear fairness
  violation) to **0.000** (fair by construction), at a real accuracy cost (0.924 → 0.907).
- **v2 → v3** — the calibrated, convex cost-minimizing decision keeps fairness (flip-rate 0.000) and
  cuts the **severe-error rate ≈ 41%** (0.051 → 0.030): far fewer opposite-emotion blunders. That is
  v3's headline, and it is a genuine **tradeoff** — accuracy falls (0.907 → 0.818) and mean distance
  *rises* (0.232 → 0.289). Mean distance rises **by design**: the raw-distance decision is already
  mean-distance-optimal (v2 can't be beaten on the average), so the only way to shrink the
  opposite-emotion *tail* is to accept more mid-distance near-misses. v3 chooses to fail *gracefully*
  — rarely catastrophically — and pays accuracy and mean distance for it, just as v2 paid accuracy
  for fairness.

> **Smoke tier.** The structurally-identical `smoke` tier (hundreds of rows, `--tier smoke`, the
> default) exists for quick runs and CI. Its numbers are noisier and not the tutorial's canonical
> figures — the table above is the reference.
