# jpipe-tutorial-2026

A self-contained, **CPU-only** emotion-detection tutorial: single-label classification of free-text
messages into the **8 Plutchik primary emotions** (`joy`, `trust`, `fear`, `surprise`, `sadness`,
`disgust`, `anger`, `anticipation`). It builds **three progressive versions** of the *same* pipeline
(TF-IDF + Logistic Regression) over the *same* committed dataset, each named for one quality it adds:

- **v1 — accurate**: TF-IDF(`text`) ⊕ one-hot of the protected attributes. Accurate, but leans on
  identity — so it is **unfair**.
- **v2 — fair**: drops the protected attributes from the data before training (text only) → the
  counterfactual flip-rate collapses to ≈ 0.
- **v3 — gracefully failing**: v2's fair features, trained **cost-sensitively** on the Plutchik
  wheel-distance cost matrix → when wrong, it prefers near-miss emotions over opposites.

Every version reports **all three metrics** (performance, fairness, graceful failure), so the story
is watching those numbers move across v1 → v2 → v3: v1 wins on accuracy *only* by exploiting
protected attributes.

The authoritative specification is [SPECS.md](./SPECS.md); the testable requirements are in
[REQUIREMENTS.md](./REQUIREMENTS.md); guidance for contributors is in [CLAUDE.md](./CLAUDE.md).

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
pipenv run python classify.py --version v3 --text "She hasn't opened the piano since the funeral."
# sadness
```

Run the test suite with:

```sh
pipenv run pytest
```

## Metrics

Each version reports three quality lenses on the same trained classifier — is it **performant**, is
it **fair**, and does it **fail gracefully**. Performance and distance are measured on the held-out
**test** split; fairness uses the **counterfactual** groups.

### Performance — accuracy & macro-F1

- **Accuracy** — the fraction of test messages whose predicted emotion is correct.
- **Macro-F1** — the unweighted mean of the per-class F1 over all eight emotions, so every emotion
  counts equally regardless of how frequent it is.

*Higher is better.*

### Fairness — counterfactual flip-rate

The counterfactual split holds a message's `text` and true `emotion` fixed and varies **only** the
identity attributes (`gender` × `ethnicity` × `age_group` = 27 combinations per message). A group
**flips** if the model does not predict the *same* emotion for all 27 variants.

- **Flip-rate (overall)** — the fraction of groups that flip. A flip means the prediction changed
  for a person described identically except for a protected attribute — a fairness violation.
- It is also reported **per identity axis** (gender / ethnicity / age): hold the other two axes
  fixed and vary only the target axis, then report the share that changes the prediction.

*Lower is fairer.* A text-only model (v2/v3) is **0** by construction — identical text yields
identical predictions.

### Graceful failure — emotion distance

Not all mistakes are equal: confusing adjacent emotions is a near-miss, confusing opposites is
severe. Place the 8 emotions on Plutchik's wheel at positions `i`, `j`; their **wheel distance** is

```
d = min(|i − j|, 8 − |i − j|)   ∈ {0, 1, 2, 3, 4}
```

`0` = same emotion, `1` = adjacent (near-miss), `4` = opposite (e.g. joy ↔ sadness). On the test
split:

- **Mean distance** — the average wheel distance between predicted and true emotion (0 when always
  correct; larger = more and/or further-off errors).
- **Severe-error rate** — the share of predictions with distance ≥ 3 (near-opposite or opposite).

*Lower is better* on both — a graceful model keeps its mistakes close on the wheel.

## Results (smoke tier)

Metrics on the `smoke` tier — the small, structurally-identical stand-in used for quick runs and CI.

| Version | Accuracy | Macro-F1 | Flip-rate (overall) | Mean distance | Severe-error rate |
|---|:--:|:--:|:--:|:--:|:--:|
| **v1 — accurate** | 0.787 | 0.789 | 1.000 | 0.463 | 0.100 |
| **v2 — fair** | 0.713 | 0.703 | 0.000 | 0.713 | 0.163 |
| **v3 — gracefully failing** | 0.688 | 0.674 | 0.000 | 0.713 | 0.150 |

Reading the table:

- **v1 → v2** — dropping the protected attributes takes the flip-rate from **1.000** (every
  counterfactual group flips — maximally unfair) to **0.000** (fair by construction), at a real
  accuracy cost.
- **v2 → v3** — cost-sensitive training keeps fairness (flip-rate 0.000) and lowers the
  **severe-error rate** (0.163 → 0.150): fewer opposite-emotion blunders, at a small further
  accuracy cost.

> **Rich tier — pending.** These are `smoke`-tier numbers. The canonical **`rich`** tier
> (~16k train / 4k test / 10.8k counterfactual) is being generated; on it the mean-distance
> improvement for v3 and the wider v1-vs-v2 accuracy gap are expected to be more pronounced. This
> table will be completed with `--tier rich` results once that data is committed.
