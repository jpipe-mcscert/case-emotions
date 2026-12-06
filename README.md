# Emotion Detection: One Classifier, Three Versions

## Authors

- **Sébastien Mosser**, Associate Professor, McMaster Centre for Software Certification
- **Kalvin Thuan-Phong Khuu**, PhD Student, McMaster Centre for Software Certification


## Overview

A model can be accurate and unfair at the same time - and it is surprisingly easy to notice only the
accuracy. This tutorial makes that tension concrete, and keeps it small enough to run end to end on any
laptop with **no GPU and no network**.

It builds the *same* emotion classifier three times over the *same* committed data, each version adding
one quality the previous one lacked. The task is deliberately classic - single-label classification of
short free-text messages into the **eight primary emotions of Plutchik's wheel** (`joy`, `trust`,
`fear`, `surprise`, `sadness`, `disgust`, `anger`, `anticipation`), with TF-IDF features and a linear
Logistic-Regression model - so the story is never about model complexity, only about the choices we
make and what each one costs.

The three versions read as a short arc about tradeoffs:

- **v1 - accurate.** The naive baseline feeds the model everything, protected attributes (gender,
  ethnicity, age) included. It is the most accurate of the three - but that accuracy leans on identity,
  and the model quietly changes its answer when *only* a person's identity changes. Accurate, and
  **unfair**.
- **v2 - fair.** One change: drop the protected attributes before training, so the model sees text
  alone. It can no longer treat two otherwise-identical messages differently - its counterfactual
  flip-rate falls to zero - and it concedes a little accuracy to get there.
- **v3 - gracefully failing.** Keeping v2's fair features, v3 changes *how it decides*: a calibrated,
  convex cost on Plutchik's wheel makes it prefer near-miss emotions over opposite ones. When it is
  wrong, it is now wrong by *less* - its severe-error rate drops - again at some cost to accuracy.
  Graceful failure has a price of its own.

Every version prints the *same* three metrics - **performance**, **fairness**, and **graceful
failure** - over the *same* data, so the lesson is simply watching those numbers move from v1 to v2 to
v3, and seeing that v1's accuracy edge came only from leaning on identity.

The authoritative specification is [SPECS.md](./specs/SPECS.md); the higher-level goals the
requirements serve are modelled in [GOALS.md](./specs/GOALS.md); the testable requirements are in
[REQUIREMENTS.md](./specs/REQUIREMENTS.md); the design decisions and their rationale are recorded as
ADRs in [DECISIONS.md](./specs/DECISIONS.md); guidance for contributors is in [CLAUDE.md](./CLAUDE.md).
The chain reads **GOALS** (why we want it) → **REQUIREMENTS** (what's testable) → **DECISIONS** (why
built this way), with **SPECS** as the authoritative *what*.

## Setup

Requires Python 3.13 and [pipenv](https://pipenv.pypa.io/).

```sh
pipenv install     # create the virtualenv and install dependencies
pipenv sync        # (reproducible) install exactly the versions pinned in Pipfile.lock
```

This one-time install step downloads the pinned dependencies from PyPI, so it needs network access.
Everything *afterwards* - training every version, classifying, and the tests - runs **CPU-only and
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

Each run also persists its fitted model, metrics and test predictions under `model/<version>/` (git-ignored,
regenerated on every run). Once a version has run, the **classify** facade loads that model and
labels arbitrary free text - no retraining, CPU-only:

```sh
pipenv run python classify.py --version v1 --text "I can't wait to see what tomorrow brings."
# anticipation
```

Run the test suite with:

```sh
pipenv run pytest
```

## Assurance case

[`justifications/`](./justifications/) holds an executable **assurance case**: an argument, written
in the [jPipe](https://www.jpipe.org) language, that the classifier meets its goals, where every piece
of evidence is checked against the repository when the argument runs. It needs the project's
development dependencies (`pipenv sync --dev`, which installs `jpipe-runner`), and the `jpipe` compiler
(`brew install mcscert/tap/jpipe`) only to recompile the arguments. Everything goes through the
Makefile in that folder:

```sh
cd justifications
make                          # list the targets
make run                      # train v1-v3 if needed, then run the complete argument
make run-r13                  # one requirement (run-g2_fates for one goal)
JPIPE_MODEL=v1 make run       # argue about v1 instead of v2: it fails Fairness
make validate                 # check the step library against every model, without running it
```

The first `make run` trains all three versions at the `rich` tier; later runs retrain only a
version whose inputs changed. The three train side by side, each spreading its cross-validation
folds over the CPU cores: about 15 seconds on a multi-core laptop, a few minutes on a single core. [`justifications/README.md`](./justifications/README.md) explains the
argument, its layout and every target.

## Metrics

Every version reports the same three lenses on its trained classifier - **performance**, **fairness**,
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
positions `i`, `j` - so a mistake's *severity* is graded, not just counted:

```
d = min(|i − j|, 8 − |i − j|)   ∈ {0, 1, 2, 3, 4}     0 = same · 1 = adjacent (near-miss) · 4 = opposite
```

A flip means the prediction changed for a person described identically except for a protected
attribute - a fairness violation; flip-rate is **0 by construction** for a text-only model (v2/v3) and
is also reported per identity axis (gender / ethnicity / age).

## Results (rich tier)

Metrics on the canonical **`rich`** tier (16k train / 4k test / 10.8k counterfactual) - reproduce
with `pipenv run python run_vN.py --tier rich`.

| Version | Accuracy | Macro-F1 | Flip-rate (overall) | Mean distance | Severe-error rate |
|---|:--:|:--:|:--:|:--:|:--:|
| **v1 - accurate** | 0.924 | 0.925 | 0.613 | 0.187 | 0.042 |
| **v2 - fair** | 0.907 | 0.908 | 0.000 | 0.232 | 0.051 |
| **v3 - gracefully failing** | 0.818 | 0.816 | 0.000 | 0.289 | 0.030 |

Reading the table - each version trades one quality for the one it is named after:

- **v1 → v2** - dropping the protected attributes takes the flip-rate from **0.613** (v1 changes its
  prediction on ~61% of the counterfactual groups when *only* identity varies - a clear fairness
  violation) to **0.000** (fair by construction), at a real accuracy cost (0.924 → 0.907).
- **v2 → v3** - the calibrated, convex cost-minimizing decision keeps fairness (flip-rate 0.000) and
  cuts the **severe-error rate by ≈ 41% relative** (0.051 → 0.030, i.e. `(0.051 − 0.030) / 0.051`):
  far fewer opposite-emotion blunders. That is
  v3's headline, and it is a genuine **tradeoff** - accuracy falls (0.907 → 0.818) and mean distance
  *rises* (0.232 → 0.289). Mean distance rises **by design**: the raw-distance decision is already
  mean-distance-optimal (v2 can't be beaten on the average), so the only way to shrink the
  opposite-emotion *tail* is to accept more mid-distance near-misses. v3 chooses to fail *gracefully*
  - rarely catastrophically - and pays accuracy and mean distance for it, just as v2 paid accuracy
  for fairness.

> **Smoke tier.** The structurally-identical `smoke` tier (hundreds of rows, `--tier smoke`, the
> default) exists for quick runs and CI. Its numbers are noisier and not the tutorial's canonical
> figures - the table above is the reference.
