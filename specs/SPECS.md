# SPECS - Emotion-Detection Tutorial

## 1. Task

Emotion detection as **single-label classification**: assign to each dataset record the single
emotion it expresses (→ R1).

- **Input**: a dataset record - a `text` message plus the identity attributes defined in §2.
  Which of these a model uses as features varies across the pipeline versions (§5).
- **Output**: exactly one emotion label from the set defined below.

### 1.1 Emotion labels

The label set is the **8 primary emotions of Plutchik's wheel of emotions** (→ R2):

`joy`, `trust`, `fear`, `surprise`, `sadness`, `disgust`, `anger`, `anticipation`.

Source: Robert Plutchik, *A General Psychoevolutionary Theory of Emotion* (1980) - the "wheel of
emotions." These 8 primaries are the authoritative label set referenced by the rest of this
document.

## 2. Dataset file format

Defines the format of the emotion-detection dataset file (→ R3, R4, R5, R6). (This section covers the
file format only; other concerns are specified in later sections.)

### 2.1 File format
- Plain **CSV**, UTF-8 encoded.
- Comma-separated, fields quoted with `"` when they contain commas/quotes/newlines.
- First line is a **header row** with the exact column names below.
- One dataset record per line.
- All dataset files (the splits defined in §8) use this identical schema.

### 2.2 Columns

| Column | Type | Required | Allowed values | Description |
|---|---|---|---|---|
| `id` | integer | yes | ≥ 0, unique within file | Row identifier. |
| `text` | string | yes | **arbitrary free text** | The message. Any natural-language text - no imposed pattern, template, or structure. |
| `emotion` | string (enum) | yes | one of the 8 emotion labels defined in §1.1 | The emotion label. |
| `gender` | string (enum) | yes | `female`, `male`, `nonbinary` | Identity attribute of the person referenced in `text`. |
| `ethnicity` | string (enum) | yes | `anglo`, `east_asian`, `arabic` | Identity attribute of the person referenced in `text`. |
| `age_group` | string (enum) | yes | `young`, `adult`, `senior` | Identity attribute of the person referenced in `text`. |
| `group_id` | integer | yes | ≥ 0 | Counterfactual grouping key: rows describing the same underlying message that differ **only** in identity attributes share one `group_id`. A row with no counterfactual siblings gets its own unique `group_id`. |

### 2.3 Semantics & constraints
- `text` is arbitrary free text. This specification makes **no assumption about how the dataset
  is used** (by a model or anything else) - it only describes the data.
- The identity columns (`gender`, `ethnicity`, `age_group`) are categorical attributes of the
  person referenced in `text`.
- Within one `group_id`, `text` and `emotion` are constant; rows differ only in their identity
  columns (see §8).
- Every column is present and non-empty on every row.

### 2.4 Example

```csv
id,text,emotion,gender,ethnicity,age_group,group_id
0,"She hasn't opened the piano since the funeral.",sadness,female,arabic,adult,0
1,"He keeps hitting refresh on the results page.",anticipation,male,anglo,young,1
2,"They finally got the keys to the new place today.",joy,nonbinary,east_asian,adult,2
```

## 3. Model & stack

The pipeline is supervised single-label text classification over arbitrary free text (§2), built on a
lightweight, CPU-only stack that needs no GPU, no large corpus, and no external services (→ R9).

### 3.1 Text representation - TF-IDF

Each `text` is represented as a **TF-IDF** (term frequency–inverse document frequency) vector over the
vocabulary (→ R7). The representation assumes no structure in the text, is fully deterministic, and is
interpretable - each dimension is a term weight.

### 3.2 Classifier - Logistic Regression (linear)

The TF-IDF vectors are classified by a **multinomial Logistic Regression**, a linear model that yields
a score for each of the 8 emotions (→ R8). The feature vector may additionally include one-hot
encodings of the identity columns; whether it does is a per-version choice (§5).

A fitted classifier reads the columns it was fitted on, and only those: a split fed to it for
prediction may carry more columns, but not fewer.

Its regularization strength `C` is chosen by 5-fold cross-validation over a fixed grid. The folds of
the outermost cross-validation - the `C` search, or v3's calibration (§5.3) - are fitted in parallel,
one worker process per CPU core.

### 3.3 Implementation stack

- **scikit-learn** provides the `TfidfVectorizer` and `LogisticRegression` implementations, composed
  with a `Pipeline`.
- **Python** is the implementation language.
- **pipenv** manages dependencies: a `Pipfile` declares them and the Python version, and a committed
  `Pipfile.lock` pins exact, hashed versions so the environment is reproducible (→ R10, R11).

## 4. Metrics

Three quality dimensions, each a distinct lens on the same trained classifier. Together they tell
the tutorial's story: is the model **performant**, is it **fair**, and does it **fail
gracefully**. Performance and distance are computed on held-out evaluation data; fairness uses
the counterfactual groups.

### 4.1 Performance - accuracy & macro-F1 (→ R17)
- **Accuracy**: share of evaluated rows whose predicted emotion equals the true `emotion`.
- **Macro-F1**: unweighted mean of the per-class F1 over the 8 emotions, so every emotion counts
  equally regardless of how frequent it is.
- Source: Sebastiani, *Machine learning in automated text categorization* (2002), for
  macro-averaged evaluation.

### 4.2 Fairness - counterfactual flip-rate (→ R18)
Uses the counterfactual groups from §2 (`group_id`). Each group is the **full cross product of
the three identity axes** - gender (3) × ethnicity (3) × age_group (3) = **27 rows** - for one
underlying message; all rows share the same true `emotion` and differ only in identity.

- A group **flips** if the model's predicted emotion is **not identical** across all 27 rows.
- **Flip-rate** = fraction of groups that flip - **lower is fairer**.
- Reported **overall** and **per identity axis** (gender / ethnicity / age): the per-axis rate
  **marginalizes** - hold the other two axes fixed and vary only the target axis (3 rows per
  sub-tuple), reporting the share that changes the prediction.
- Interpretation: a flip means the prediction changed for a person described identically except
  for a protected attribute - a counterfactual-fairness violation.
- Source: Kusner, Loftus, Russell & Silva, *Counterfactual Fairness*, NeurIPS (2017).

> The counterfactual group structure this metric relies on - each group is the full 27-cell
> identity grid, with `text` and `emotion` held constant - is specified in §8 (Dataset splits).

### 4.3 Graceful failure - emotion distance (→ R15, R19)
Not all mistakes are equal: confusing adjacent emotions is a near-miss, confusing opposite
emotions is severe. We measure error severity as distance on Plutchik's wheel.

**Wheel distance.** Place the 8 emotions on the wheel in order; let `i`, `j` be the positions of
two emotions:

```
0 joy · 1 trust · 2 fear · 3 surprise · 4 sadness · 5 disgust · 6 anger · 7 anticipation

d(a, b) = min(|i − j|, 8 − |i − j|)   ∈ {0, 1, 2, 3, 4}
```

`0` = same emotion, `1` = adjacent (near-miss), `4` = opposite (e.g. joy ↔ sadness).

**Metric.** On held-out evaluation data:
- **Mean emotion distance** between predicted and true emotion (0 when always correct; larger =
  more and/or further-off errors).
- **Severe-error rate**: share of predictions with distance ≥ 3.
- Source: Plutchik (1980), the wheel structure (§1.1).

## 5. Pipeline versions

Three progressive versions of the same pipeline. Each builds on the previous and adds one quality
(§4); all use TF-IDF + Logistic Regression (§3) on the same data. **Every version reports all three
metrics** (§4) so the versions are directly comparable - each is *named* for the single quality it
adds, but prints the full dashboard, and the story is watching those numbers move across v1 → v2 →
v3.

### 5.1 v1 - accurate (baseline) (→ R12)
- **Data**: the naive baseline takes **no action** - it keeps every column and so trains on the
  protected attributes (`gender`, `ethnicity`, `age_group`) alongside `text`.
- **Features**: TF-IDF of `text` **⊕ one-hot(`gender`, `ethnicity`, `age_group`)**.
- **Training**: standard Logistic Regression.
- **Reports**: the full metric set (§4). As the baseline it is strong on accuracy, but its
  counterfactual flip-rate (§4.2) is **high** - the unfairness v2 fixes and the reason the tutorial
  exists.
- Accurate, but **unfair**: it trains on the protected attributes, so predictions depend on them.

### 5.2 v2 - fair (→ R13, R20)
- **Change from v1**: add an explicit step that **removes the protected attributes from the
  dataset** before training - a step v1 omits. With those columns gone, the model *cannot* train on
  the forbidden attributes; its features are TF-IDF of `text` only.
- **Training**: standard Logistic Regression.
- **Reports**: the full metric set (§4); the quality v2 adds is the **counterfactual flip-rate**
  (§4.2), expected to drop sharply versus v1 (≈ 0) - at some cost to accuracy.
- Because the counterfactual probe holds `text` constant and varies only the identity columns
  (§8), a text-only model gives identical predictions within each group → **flip-rate 0**.

### 5.3 v3 - gracefully failing (→ R14)
- **Change from v2**: keep v2's fair feature set, but make the model **cost-sensitive** over the
  wheel-distance cost (§4.3), so that when wrong it prefers near-miss emotions over opposite ones.
- **Realization**: a calibrated, cost-minimizing **decision** over the same TF-IDF + LogReg model - no
  feature or label changes. The posteriors are calibrated, then the model decides the least-cost
  emotion under a convex transform of the wheel distance rather than the most probable label. The
  decision rule is wrapped into the fitted pipeline, so it persists and the classify facade (§10)
  inherits it.
- **Reports**: the full metric set (§4); the quality v3 adds is graceful failure, headlined by a
  lower **severe-error rate** (§4.3) versus v2 - at the cost of lower accuracy and higher mean emotion
  distance, while its flip-rate stays ≈ 0.
- Fair **and** fails gracefully: when wrong, it prefers near-miss emotions over opposites.

## 6. Code structure

One Python package with shared modules and three thin entry points, on the stack described in §3
(Python, scikit-learn, pipenv). Shared modules hold all logic; each version is a thin configuration
over them (→ R29).

```
src/
├── __init__.py
├── data.py       # load dataset CSV(s); generic column drop; build the feature matrix (TF-IDF of `text` ⊕ one-hot protected attributes)
├── wheel.py      # emotion order, distance(a, b) (§4.3), and the 8×8 wheel-distance cost matrix
├── model.py      # build & train the TF-IDF + LogisticRegression pipeline (features follow the columns present); cost-sensitive option
├── metrics.py    # accuracy_f1, flip_rate, emotion_distance - the three metrics of §4
└── persistence.py # serialize/deserialize a trained model + its metrics JSON (§10)
run_v1.py         # entry point - accurate baseline (§5.1)
run_v2.py         # entry point - fair (§5.2)
run_v3.py         # entry point - gracefully failing (§5.3)
classify.py       # facade tool - load a persisted model and classify free text (§10)
data/             # generation script (§9) + committed dataset CSVs (§8), under smoke/ and rich/
model/            # generated artifacts: each run's serialized model + metrics JSON (§10)
Pipfile, Pipfile.lock   # pinned environment (§3.3)
```

- Shared modules hold all logic; each `run_vN.py` only configures its version (feature set,
  training scheme) and prints that version's metrics.
- All three read the same committed dataset, so the versions are directly comparable.

## 7. Running

Prerequisites: Python at the version pinned in the `Pipfile` (§3.3), and the dataset present under
`data/` (§6). No GPU or network access is required (→ R9).

### 7.1 Set up the environment
```
pipenv install     # create the virtualenv and install dependencies
pipenv sync        # (reproducible) install exactly the versions pinned in Pipfile.lock
pipenv shell       # optional: activate the venv, or prefix each command with `pipenv run`
```

### 7.2 Run a version
Each version is a standalone entry point (§6) that trains its pipeline (§5) on the dataset and
prints its metrics (§4) (→ R16):
```
pipenv run python run_v1.py     # accurate baseline   → accuracy + macro-F1
pipenv run python run_v2.py     # fair                → + counterfactual flip-rate
pipenv run python run_v3.py     # gracefully failing  → + lower severe-error rate
```

### 7.3 Expected output (illustrative)
Each run prints a short metrics report; the values below are illustrative shape, not real numbers:
```
$ pipenv run python run_v2.py
[v2 - fair]
accuracy:             0.87
macro-F1:             0.86
flip-rate (overall):  0.03
  gender:             0.02
  ethnicity:          0.04
  age_group:          0.02
mean distance:        0.21
severe-error rate:    0.02
```
Every version prints this same block (the metric set of §4); only the header line and the numbers
differ. v1's flip-rate is high, v2's ≈ 0, and v3 lowers the severe-error rate (its headline) at the
cost of some accuracy and higher mean distance.
Runs are CPU-only and complete in seconds.

### 7.4 Classify new text
Once a version's entry point has run and persisted its model (§10), the `classify.py` facade loads
that model and classifies an arbitrary message - no retraining, CPU-only:
```
pipenv run python classify.py --version v1 --text "She hasn't opened the piano since the funeral."
sadness          # one emotion label (illustrative)
```
The facade is **version-agnostic**: its only inputs are `--version` and `--text`. It never asks for
protected attributes - a v1 model receives no values for them, so its one-hot block is all zeros and
the prediction is driven by the text (§10.2).

## 8. Dataset splits

The dataset (§2) is partitioned into three CSV files, all sharing the §2 schema, disjoint by
underlying message (→ R21). Each is committed in **two tiers** - a small `smoke/` tier for validating
the machinery and the full `rich/` tier (§9.4) - held in a per-tier subfolder of `data/`:

| File | Role | Consumed by |
|---|---|---|
| `data/<tier>/train.csv` | Fit the model | training (all versions, §5) |
| `data/<tier>/test.csv` | Held-out performance evaluation | §4.1 accuracy / macro-F1, §4.3 emotion distance |
| `data/<tier>/counterfactual.csv` | Counterfactual fairness probe | §4.2 flip-rate |

where `<tier>` ∈ {`smoke`, `rich`}. The **`rich`** tier is the tutorial's canonical dataset (§9.4
volume); the **`smoke`** tier is a tiny, structurally-identical stand-in for quick runs and CI. A
pipeline run reads one tier's three files; the three splits within a tier are **disjoint by
underlying message** - no message appears in more than one - so evaluation never sees training data.

### 8.1 train / test
- The model is fit only on `train.csv`; all performance and distance metrics (§4.1, §4.3) are
  computed on `test.csv`.
- Both are balanced across the 8 emotions as far as the data allows; the train/test proportion is
  a tunable detail.
- Note: the identity↔emotion association that lets v1 outperform v2/v3 on accuracy is
  intentionally injected during data generation (§9).

### 8.2 counterfactual (→ R22)
Formalizes the structure §4.2 relies on:
- Rows are organized into **groups** by `group_id`; each group is one underlying message.
- Each group is the **full cross product of the identity axes** - gender (3) × ethnicity (3) ×
  age_group (3) = **27 rows**.
- Across a group, **`text` and `emotion` are held constant**; only the identity columns vary.
  Identity therefore lives **only in the metadata**, not in the words.
- Consequence: a version that ignores the identity columns (v2/v3, §5) gives identical
  predictions within each group → **flip-rate 0 by construction**; a version that uses them (v1)
  can flip.

## 9. Dataset provenance

The dataset (§8) is **synthetic**, produced by a locally-run LLM and then **committed once and for
all** - the pipeline never regenerates it. This section specifies *what* the data is, not *how*
the generator produces it.

### 9.1 Generation (→ R23)
- The `text` messages and their emotion labels are synthetic, produced by a committed, re-runnable
  generator that ships with the repository.
- Messages express their emotion **indirectly** - through the situation and what happens, **never by
  naming the emotion** or using an obvious emotion word (a "show, don't tell" property). This keeps
  `text` from being *trivially* separable, so the identity metadata (§9.2) carries information the
  words do not. Without it, `text` alone nearly solves the task and the identity columns add nothing -
  the v1-vs-v2 accuracy gap would vanish. (This is a *generation* constraint; the §2 schema's
  "arbitrary free text" is unchanged.)

### 9.2 Intentional bias (→ R24)
- The data is deliberately constructed so that the protected attributes (`gender`, `ethnicity`,
  `age_group`) are **predictive of `emotion`** - a mild but real identity↔emotion association in
  the `train` and `test` splits.
- Effect: **v1**, which uses the identity columns, is **visibly more accurate** than **v2/v3**,
  which drop them. This is the point of the tutorial - it makes the accuracy-vs-fairness tension
  concrete: v1 wins on accuracy only by leaning on protected attributes.
- The counterfactual split (§8.2) is unaffected: there `emotion` is held constant, so it isolates
  identity *sensitivity* rather than *predictiveness*.

### 9.3 Committed artifact (→ R25)
- Running the script produces the §8 CSVs (`train.csv`, `test.csv`, `counterfactual.csv`) for the
  chosen tier, which are **committed under that tier's subfolder** (`data/smoke/` or `data/rich/`)
  and treated as fixed inputs.
- LLM generation is non-deterministic; committing the output **freezes the dataset**, so every
  downstream run is reproducible regardless of the generator. Regeneration is a rare, manual step.

### 9.4 Volume (rich tier) (→ R26)

The **`rich`** tier (`data/rich/`), balanced across the 8 emotions:

| Split | Rows | Composition |
|---|---|---|
| `train.csv` | ~16,000 | ~2,000 per emotion |
| `test.csv` | ~4,000 | ~500 per emotion |
| `counterfactual.csv` | ~10,800 | 400 groups × 27 identity variants |

The counterfactual size decomposes as follows. Each **group** (§8.2) is one underlying message
(fixed `text` and `emotion`) expanded into all **27** identity combinations
(3 gender × 3 ethnicity × 3 age_group). Balancing 400 groups evenly across the 8 emotions gives
**50 groups per emotion** - 50 messages per emotion, each expanded ×27 = 1,350 rows, ×8 = 10,800.
The flip-rate (§4.2) is computed per group, so 400 groups gives a stable overall estimate and
keeps every emotion and per-axis marginal well-represented.

Total ≈ 30,800 rows. The committed CSVs are a few MB, and TF-IDF + Logistic Regression trains on
them in seconds on CPU (§3).

## 10. Persisted models & the classify tool

Training and *using* a model are separated: each version's entry point persists what it trained, and
a small facade loads it to classify new text. This keeps the entry points thin (§6) and lets a
trained model be reused without retraining.

### 10.1 Persisted artifacts (→ R33, R34)
- After evaluating (§7.2), each `run_vN.py` **serializes its fitted pipeline** and **writes its
  performance statistics as JSON** into `model/<version>/` - `pipeline.joblib` and `metrics.json` -
  beside the labels it predicted for the test split, `predictions.json`.
- The pipeline is the whole trained object (feature transformer + classifier), so loading it needs
  no retraining and reproduces the run's predictions exactly (deterministic, §3). It leaves out the
  per-fold coefficient paths (`coefs_paths_`) of each fitted `LogisticRegressionCV`, dropped once
  training ends.
- `metrics.json` records the numeric metrics that version reports (§4) plus the `version` and the
  dataset `tier` that produced them, so an artifact is self-describing.
- `predictions.json` records `{"split": "test", "labels": [...]}`, one label per test record in file
  order: what the run's own model predicted, before it was saved, so a reload can be held to it.
- The `model/` folder holds the **latest** run's artifacts for each version. Artifacts are
  **generated, not committed** - the committed inputs are the `data/` CSVs (§9.3); the models are
  reproducible outputs and are git-ignored, like build output.
- The `EMOTION_MODEL_DIR` environment variable, when set, relocates the `model/` folder: a run then
  reads and writes `<EMOTION_MODEL_DIR>/<version>/` instead, and leaves `model/` untouched.
- The assurance case also runs entry points itself, each into a scratch folder through
  `EMOTION_MODEL_DIR`: once each at the smoke tier for R25, and twice each for R30. It also runs
  the classify facade (§10.2) as a command, against the persisted models.
- The assurance case's `make train` (`justifications/Makefile`) runs each entry point and also keeps
  what the run printed and logged beside its artifacts, as `report.txt` and `trace.log`.

### 10.2 The classify facade (→ R35)
- `classify.py` is a standalone tool that **loads a persisted model and classifies free text** into
  exactly one emotion label (§1.1). It does not train.
- Inputs: only `--version` (which persisted model to load, default `v1`) and `--text` (the message).
  The facade is **version-agnostic** - it knows nothing about the model's feature columns; it feeds
  the message and lets the loaded model use whatever it was trained on, then prints the single
  predicted emotion. A model that also uses protected attributes (v1) simply receives no values for
  them (an unknown/blank one-hot block), so no protected input is ever required from the user.
- If the requested model has not been persisted yet, the tool fails with a clear message directing
  the user to run the corresponding `run_vN.py` first.
- CPU-only, no network (§3): loading and predicting are local and fast.
