# DECISIONS - Architecture Decision Records

This log records the **design and implementation decisions** behind the pipeline - *why* a particular
value, algorithm, or data design was chosen - as lightweight **Architecture Decision Records** (ADRs;
Michael Nygard, 2011). It complements [`REQUIREMENTS.md`](./REQUIREMENTS.md): the requirements say
*what is testable*, and this file records *why the implementation realizes them the way it does*.

**Traceability is one-directional: DECISIONS → REQUIREMENTS.** Each record's **Traces** field names the
requirement(s) (`Rnn`, defined in [`REQUIREMENTS.md`](./REQUIREMENTS.md)) that the decision realizes.
`REQUIREMENTS.md` stays agnostic of design decisions - it never points back here. Records cite
**requirements only**, never spec sections: a requirement is the stable anchor, and a decision realizes
a requirement.

**Records are grouped to follow the v1 → v2 → v3 progression the tutorial teaches.** The
**Foundations** block holds the decisions shared by all three versions; then each version's block holds
only the decision(s) it *adds* - v1 keeps the protected attributes, v2 drops them, v3 makes the decision
cost-sensitive. New decisions supersede old ones with a new record rather than rewriting an old one.

**Record template:**

```
## ADR-NNN - <title>
- **Status:** Accepted - YYYY-MM-DD
- **Traces:** Rnn (, Rnn …)
- **Context:** the forces / problem.
- **Evidence:** data behind the call (tables where relevant).
- **Decision:** what was chosen.
- **Consequences:** tradeoffs and what changed as a result.
```

## Index

| ADR | Title | Traces | Status |
|-----|-------|--------|--------|
| **Foundations (all versions)** | | | |
| [ADR-001](#adr-001--dataset-design-identity-neutral-show-dont-tell-text-bias-only-in-metadata) | Dataset design: identity-neutral "show-don't-tell" text; bias only in metadata | R24, R23, R20 | Accepted |
| [ADR-002](#adr-002--determinism-and-seeding-strategy) | Determinism and seeding strategy | R30 | Accepted |
| [ADR-003](#adr-003--tf-idf-as-the-text-feature-representation) | TF-IDF as the text feature representation | R7 | Accepted |
| [ADR-004](#adr-004--multinomial-logistic-regression-as-the-classifier) | Multinomial Logistic Regression as the classifier | R8 | Accepted |
| [ADR-005](#adr-005--select-logistic-regression-c-by-cross-validation-not-a-fixed-c) | Select Logistic-Regression `C` by cross-validation (not a fixed `C`) | R8 | Accepted |
| [ADR-006](#adr-006--pipenv-with-a-committed-pipfilelock-for-a-reproducible-environment) | pipenv + committed `Pipfile.lock` for a reproducible environment | R10, R11 | Accepted |
| [ADR-007](#adr-007--object-oriented-shared-design-mechanism-in-src-policy-in-run_vnpy) | Object-oriented shared design (mechanism in `src/`, policy in `run_vN.py`) | R29 | Accepted |
| [ADR-008](#adr-008--stdlib-logging-for-per-step-traceability) | stdlib `logging` for per-step traceability | R27 | Accepted |
| [ADR-009](#adr-009--code-legibility-numbered-step-comments--type-hints--docstrings) | Code legibility: numbered step comments + type hints + docstrings | R28, R31 | Accepted |
| [ADR-010](#adr-010--pytest-unit-tests-for-the-load-bearing-logic) | pytest unit tests for the load-bearing logic | R32 | Accepted |
| [ADR-011](#adr-011--artifact-formats--layout-utf-8-csv-tiered-split-dirs-joblibjson-persistence) | Artifact formats & layout: UTF-8 CSV, tiered split dirs, joblib/JSON persistence | R3, R21, R33, R34 | Accepted |
| **v1 - accurate (baseline)** | | | |
| [ADR-012](#adr-012--v1-feature-encoding-keep-protected-attributes-one-hot-with-handle_unknownignore) | v1 feature encoding: keep protected attributes, one-hot with `handle_unknown="ignore"` | R12, R35 | Accepted |
| **v2 - fair** | | | |
| [ADR-013](#adr-013--v2-fairness-by-column-removal-drop-the-protected-attributes-from-the-data) | v2 fairness by column removal (drop the protected attributes from the data) | R13, R20 | Accepted |
| **v3 - gracefully failing** | | | |
| [ADR-014](#adr-014--v3-cost-sensitive-decision-calibrated-convex-cost-minimizing-rule-p15) | v3 cost-sensitive decision: calibrated convex cost-minimizing rule (p=1.5) | R14 | Accepted |
| [ADR-015](#adr-015--a-fitted-classifier-reads-the-columns-it-was-fitted-on) | A fitted classifier reads the columns it was fitted on | R1, R13 | Accepted |

---

# Foundations (all versions)

## ADR-001 - Dataset design: identity-neutral "show-don't-tell" text; bias only in metadata

- **Status:** Accepted - 2026-07-11
- **Traces:** R24, R23 (also underpins R20)

**Context.** R24 requires the generator to inject an identity↔emotion association so the protected
attributes are predictive of `emotion`, and R23 requires the dataset to come from a committed,
re-runnable generator that ships with the repository. For that signal to teach the intended lesson, two
things must hold at once: (a) the free-text `text` must carry **no** identity cue and must not **name**
its emotion, so a text-only model (v2/v3) cannot cheat on either; and (b) the identity↔emotion
association must live **only** in the metadata columns, so it is v1 - which reads those columns - that
gains the accuracy.

**Decision.** The generator is a single Python script committed at `data/generate.py` (realizing R23 -
Python and the `data/` location keep it self-contained and re-runnable with the rest of the stack). It
writes **identity-neutral, indirect** text - a `NEUTRALITY_BLOCKLIST` strips identity cues, and
"show-don't-tell" is enforced by an `EMOTION_TELLS` per-emotion blocklist with `names_its_emotion()` at
generation and a `_check_indirect()` validator that aborts the run if an emotion word slips through. The
identity↔emotion association is a **synthetic, metadata-only** bias injected by `BiasAssigner` at
strength `BIAS_STRENGTH = 0.7` - deliberately *not* real-world stereotypes. The mapping itself is
**seeded-random**: for each of the 24 (axis, emotion) pairs the generator draws one "preferred" value
with the fixed project seed (so it is deterministic for that seed, arbitrary by design, and
*uncalibrated* - emotions may share a preferred value on an axis). At `BIAS_STRENGTH = 0.7` a row takes
its emotion's preferred value on each axis with probability 0.7, else a uniform other value. The
counterfactual split carries no bias (every group is the full uniform 27-cell identity grid).

**Evidence.** `BIAS_STRENGTH = 0.7` was **accepted without a sweep**: the dataset is frozen and committed
(R25), so re-sweeping the strength would require regenerating the data (a rare manual step, out of the
pipeline). The realized effect is confirmed downstream - with this data v1 (which reads identity)
reaches accuracy 0.924 vs text-only 0.907 (see ADR-005), the measurable gap the tutorial is built on.

**Consequences.** Because `text` is identity-neutral, a text-only model gives identical predictions
across a counterfactual group → **flip-rate 0 by construction** (this is what makes R20 hold for v2/v3).
Because the emotion signal in the metadata is real, v1 exploits it and out-performs v2 - the measurable
v1 > v2 gap the tutorial is built on. The synthetic bias is arbitrary by design, so the tutorial
demonstrates the *mechanism* of identity leakage without encoding a real stereotype.

**Known inconsistencies (frozen generator; no data change).**
- The prompt asks the LLM for messages of **6–18 words** (`generate.py:142`), but the acceptance filter
  keeps **4–30** words (`generate.py:553`). The committed data reflects the enforced **4–30** band; the
  prompt figure is aspirational guidance to the model, not the ground truth.
- The generator records its local model as `gemma4:12b` (`generate.py:98`). The exact local model is an
  implementation detail; the tag is recorded as-run and is not independently verified here.

---

## ADR-002 - Determinism and seeding strategy

- **Status:** Accepted - 2026-07-11
- **Traces:** R30

**Context.** R30 requires deterministic, reproducible runs. Stochasticity enters in two places: the
classifier (the cross-validated `C` search and, for v3, probability calibration - both fold-based) and
the dataset generator (message shuffling and the bias draws). Reproducibility must hold without relying
on incidental ordering.

**Decision.** Fix a **single project seed** `RANDOM_STATE = 20260710` (`src/__init__.py`), passed to
every stochastic estimator (`LogisticRegressionCV`, and through it the calibration wrapper). The `C`
search and calibration use **unshuffled `StratifiedKFold`** (scikit-learn's default), so the folds are
fixed with no shuffle seed to manage. The frozen generator (`data/generate.py`) uses its own
`RANDOM_SEED = 20260710` with **separate `Random` instances** for the builder's row shuffle and the
`BiasAssigner`, consumed in a fixed train-then-test order.

**Evidence.** Determinism is binary and is checked mechanically: the persistence round-trip test asserts
a reloaded model reproduces the saved model's predictions exactly. The seed *value* is arbitrary (a
date); only its fixedness matters.

**Consequences.** The same inputs yield the same numbers on any CPU (R30, reinforcing R10/R11/R25). The
seed is coupled to the frozen data: regenerating would need both the same seed and the same generator,
which is why the CSVs are committed rather than reproduced (ADR-001, ADR-011).

---

## ADR-003 - TF-IDF as the text feature representation

- **Status:** Accepted - 2026-07-11
- **Traces:** R7

**Context.** R7 requires a deterministic, interpretable, CPU-only numeric feature vector derived from
each message's words. Several representations could satisfy it (bag-of-words counts, hashing, learned
embeddings), trading off interpretability, cost, and whether they need a GPU or a large pretrained
corpus.

**Decision.** Represent each `text` as a **TF-IDF** vector (`sklearn.feature_extraction.text.TfidfVectorizer`)
over **unigrams and bigrams** (`ngram_range=(1, 2)`); the other parameters stay at scikit-learn defaults
(`min_df=1`, `sublinear_tf=False`, l2 norm, default token pattern). It assumes no structure in the text,
up-weights discriminative terms, is fully deterministic and inspectable (each dimension is a term or
two-word phrase), and needs no GPU or external corpus - the classical vector-space model for text
classification. **scikit-learn** is the toolkit: it provides the canonical `TfidfVectorizer` and a
`Pipeline` to compose the stages, so **Python** is the implementation language (this choice is shared
with ADR-004 and ADR-006).

**Sources.** Salton & Buckley, *Term-weighting approaches in automatic text retrieval* (1988);
Sebastiani, *Machine learning in automated text categorization*, ACM Computing Surveys (2002).

**Evidence.** A rich-tier sweep of the text-only (v2) pipeline shows bigrams buy ≈ **+1.7 pt** accuracy
over unigrams for a small, interpretable cost (two-word phrases remain readable features), so bigrams are
adopted:

| ngram_range | min_df | sublinear_tf | Accuracy | Macro-F1 |
|---|---|---|--:|--:|
| (1,1) · 1 · False (unigram baseline) | | | 0.890 | 0.891 |
| (1,1) · 2 · False | | | 0.887 | 0.888 |
| **(1,2) · 1 · False (shipped)** | | | **0.907** | **0.908** |
| (1,2) · 1 · True | | | 0.908 | 0.908 |

Only `ngram_range` is changed; `min_df=1` and `sublinear_tf=False` are kept - the `sublinear_tf=True`
variant is within noise (0.908 vs 0.907), so the simpler default stands. All metrics quoted elsewhere in
this log (ADR-005, ADR-014) are computed with this shipped `(1, 2)` configuration.

**Consequences.** Features stay human-readable and align with the linear model's weights, keeping the
whole pipeline transparent (R7, R8). No pretrained assets, so the tutorial remains self-contained and
runs on CPU in seconds (R9). The one-hot protected-attribute block (v1) is concatenated onto this
TF-IDF vector (ADR-012).

---

## ADR-004 - Multinomial Logistic Regression as the classifier

- **Status:** Accepted - 2026-07-11
- **Traces:** R8

**Context.** R8 requires an interpretable linear model that yields a per-emotion score. The candidates
that fit a CPU-only, deterministic, transparent tutorial are linear (logistic regression, linear SVM,
naive Bayes); heavier neural/transformer classifiers are ruled out by R9 and the transparency goal.

**Decision.** Classify the feature vectors with a **multinomial Logistic Regression**
(`sklearn.linear_model`, **L-BFGS** solver, **l2** penalty, multinomial for multiclass - all
scikit-learn defaults except iteration count). `max_iter` is raised to **`_MAX_ITER = 2000`** because the
TF-IDF feature space needs more than the default 100 iterations to converge. It is a strong, cheap,
interpretable baseline whose per-class weights are directly readable, and it produces calibrate-able
posteriors that v3's cost-sensitive decision (ADR-014) builds on. Its regularization strength `C` is
selected per [ADR-005](#adr-005--select-logistic-regression-c-by-cross-validation-not-a-fixed-c).

**Sources.** Sebastiani, *Machine learning in automated text categorization*, ACM Computing Surveys
(2002); Genkin, Lewis & Madigan, *Large-Scale Bayesian Logistic Regression for Text Categorization*,
Technometrics (2007).

**Evidence.** `_MAX_ITER = 2000` is a convergence cap (documented-only): the solver must reach
convergence, and the exact ceiling is not otherwise load-bearing. Solver/penalty are the scikit-learn
defaults.

**Consequences.** Linear weights over TF-IDF terms make predictions inspectable (R8). The model is
deterministic given a fixed solver and seed (R30, ADR-002) and trains in seconds on CPU (R9). Because it
exposes per-class probabilities, v3 can wrap it in a calibrated cost-minimizing decision without changing
the model or the features (ADR-014).

---

## ADR-005 - Select Logistic-Regression `C` by cross-validation (not a fixed `C`)

- **Status:** Accepted - 2026-07-11
- **Traces:** R8

Sits under [ADR-004](#adr-004--multinomial-logistic-regression-as-the-classifier) (which chooses
Logistic Regression to realize R8); this record fixes only that classifier's `C`.

**Context.** R8 asks for an interpretable linear classifier; ADR-004 realizes it as a multinomial
Logistic Regression, which leaves its inverse-regularization strength `C` open. scikit-learn's default
`C = 1.0` over-regularizes this task's **mixed** feature space: the dense one-hot protected-attribute
columns (value 1.0) swamp the many tiny TF-IDF weights under the shared L2 penalty, so the model
underfits the text. Concretely, v1 (which keeps the protected attributes) then fails to exploit them and
does **not** out-perform the text-only v2 - which would collapse the tutorial's central premise that v1
buys accuracy by leaning on identity.

**Decision.** Choose `C` by 5-fold cross-validation (`LogisticRegressionCV`) over a shared grid
`C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)`, scoring by **accuracy**, using the **same** grid and
folds (`CV_FOLDS = 5`) for every version so v1/v2/v3 stay comparable. `scoring="accuracy"` (rather than
macro-F1 or log-loss) and `CV_FOLDS = 5` are conventional choices, not tuned; the folds are unshuffled
`StratifiedKFold` (ADR-002).

**Evidence.** Rich-tier re-affirmation of the selection and the intended gap:

| Version | Feature space | Selected `C` | Accuracy |
|---|---|--:|--:|
| v1 (keeps protected attrs) | text ⊕ one-hot | **10** | **0.924** |
| v2 (text-only) | text | 10 | 0.907 |

Both versions select `C = 10` (a weaker penalty than the scikit-learn default `C = 1.0`); v1 exploits the
identity columns and out-performs the text-only v2 (0.924 > 0.907) - the intended accuracy gap. Fixing
`C = 1.0` instead over-regularizes the mixed feature space and erases that gap, which is the whole reason
`C` is cross-validated. `CV_FOLDS = 5` also doubles as the fold count for v3's calibration (ADR-014).

**Consequences.** Determinism is preserved: the folds are unshuffled `StratifiedKFold`, so selection is
reproducible (R30, ADR-002). Every version pays one CV search at train time - modest on CPU. The folds
are fitted in parallel, one worker per core (`N_JOBS = -1`): they are independent and gathered in a
fixed order, so the selected `C` and every prediction are the same whatever the core count, and only
the wall-clock time changes (all three rich-tier versions train in well under a minute on a multi-core
laptop). Only the outermost cross-validation is parallel - the `C` search for v1/v2, the calibration
folds for v3, whose searches then run one after the other: nesting both would start a thread per core
inside every fold's process and oversubscribe the CPU, for a gain of about 10% on an 18-core machine. Once trained, each search drops its per-fold
coefficient paths (`coefs_paths_`): prediction reads only the refit `coef_`, and the paths were ~96% of
a persisted pipeline - v3, which holds one search per calibration fold, shrinks from ~630 MB to ~19 MB
(ADR-011).

---

## ADR-006 - pipenv with a committed `Pipfile.lock` for a reproducible environment

- **Status:** Accepted - 2026-07-11
- **Traces:** R10, R11

**Context.** R10 requires dependencies pinned to exact versions and R11 requires the environment to be
reconstructible to exactly those versions from a committed lock. Python offers several ways to do this
(pip + `requirements.txt` with hashes, poetry, conda, pipenv).

**Decision.** Manage the environment with **pipenv**: a `Pipfile` declares the dependencies and the
Python version, and a committed **`Pipfile.lock`** pins exact, hashed versions. `pipenv sync` installs
precisely the locked versions (R10, R11).

**Consequences.** Anyone re-running the tutorial gets the identical dependency set, so results
reproduce (R10, R11). The lock is a committed artifact, versioned alongside the frozen data (R25). No
change to the pipeline code - this is purely an environment decision.

---

## ADR-007 - Object-oriented shared design (mechanism in `src/`, policy in `run_vN.py`)

- **Status:** Accepted - 2026-07-11
- **Traces:** R29

**Context.** R29 requires the three versions to share one implementation with no logic duplicated
across entry points - v1/v2/v3 differ only by policy (which columns, whether the decision is
cost-sensitive). The risk is copy-pasted `run_vN.py` scripts that drift apart.

**Decision.** Put **all mechanism in object-oriented `src/` modules** (`Dataset`, the model/feature
classes, `metrics`, `wheel`, `ModelStore`) and keep each `run_vN.py` **thin** - it only configures its
version and prints metrics. v2/v3 call the generic `Dataset.drop(*PROTECTED_ATTRIBUTES)` (ADR-013); v3
additionally flips the cost-sensitive flag (ADR-014).

**Consequences.** A change lands in one place and all three versions inherit it (R29); the versions
stay directly comparable because only their configuration differs. Duplicated logic across entry points
is treated as a defect to be pushed down into `src/`.

---

## ADR-008 - stdlib `logging` for per-step traceability

- **Status:** Accepted - 2026-07-11
- **Traces:** R27

**Context.** R27 requires a traceable record of each pipeline step's start so a run can be followed and
diagnosed. Options range from bare `print`, to the standard library `logging`, to a third-party logging
framework.

**Decision.** Use Python's **standard `logging` module** - a module-level `logger =
logging.getLogger(__name__)` per module, at a configurable level, logging the start of each pipeline
step. `print` is reserved for the final metrics report only.

**Consequences.** Runs are traceable at a configurable verbosity with no added dependency (R9, R27).
Keeping tracing out of `print` leaves the metrics report clean and machine-scrapeable.

---

## ADR-009 - Code legibility: numbered step comments + type hints + docstrings

- **Status:** Accepted - 2026-07-11
- **Traces:** R28, R31

**Context.** R28 requires the pipeline's ordered stages to be identifiable in the source and R31
requires every module, class, and function to be self-documenting. Both are legibility properties with
many possible conventions.

**Decision.** Adopt two conventions: **numbered step comments** marking each stage so a pipeline reads
top-to-bottom as its stages (`# Step 1 - load dataset`, `# Step 2 - build features`, …), and **type
hints plus a docstring on every module, class, and function**.

**Consequences.** The pipeline's structure is visible without running it, and signatures document
themselves (R28, R31). The conventions are enforced by review rather than tooling in this tutorial.

---

## ADR-010 - pytest unit tests for the load-bearing logic

- **Status:** Accepted - 2026-07-11
- **Traces:** R32

**Context.** R32 requires the load-bearing logic - the wheel distance, the three metrics, and dataset
loading - to be covered by automated tests, so a regression is caught mechanically rather than by
inspection.

**Decision.** Provide a **pytest** suite under `tests/` covering `wheel.distance`, the three metrics
(`accuracy_f1`, `flip_rate`, `emotion_distance`), and dataset loading / feature-space construction.
Tests run via `pipenv run pytest`.

**Consequences.** The pure functions the whole pipeline depends on are verified in isolation (R32),
and the suite runs in seconds on CPU (R9). Tests are the executable check behind R15's definition and
the metrics R17–R19.

---

## ADR-011 - Artifact formats & layout: UTF-8 CSV, tiered split dirs, joblib/JSON persistence

- **Status:** Accepted - 2026-07-11
- **Traces:** R3, R21, R33, R34

**Context.** R3 fixes the dataset schema, R21 the three disjoint splits committed as fixed inputs, and
R33/R34 the persistence of a trained model and its metrics - but each leaves the concrete *format and
on-disk layout* open.

**Decision.** Serialize the dataset as **UTF-8 CSV** (the columns of R3), committed per tier under
`data/smoke/` and `data/rich/` - a small `smoke` tier for CI and the canonical `rich` tier (R21, R26).
Persist each run's fitted pipeline as **`pipeline.joblib`** and its statistics as **`metrics.json`**
(self-describing: version + tier) under `model/<version>/`; `model/` is generated, not committed
(R33, R34). The pipeline is persisted without the cross-validation search's per-fold coefficient
paths, which prediction never reads (ADR-005).

**Consequences.** CSV keeps the data open and diffable (R3); joblib round-trips the whole scikit-learn
pipeline so a model reloads without retraining and reproduces predictions exactly (R30); JSON metrics
are self-describing and machine-readable. The tiered layout lets a run pick one tier's three files
without touching the pipeline code.

---

## ADR-015 - A fitted classifier reads the columns it was fitted on

- **Status:** Accepted - 2026-12-06
- **Traces:** R1, R13

**Context.** The versions differ in the columns they train on: v1 keeps the protected attributes, v2
and v3 drop them (ADR-013). Before this decision, `EmotionClassifier.predict` handed the whole split it
was given to the pipeline, so every caller had to feed a version the columns it was trained on - and
so had to know which versions are fair. The assurance case restated that policy in its own library
(`FAIR_VERSIONS = {"v2", "v3"}`) to feed each persisted model, which is a second copy of a decision
that belongs to the entry points (ADR-007). scikit-learn's `ColumnTransformer` already selected its
columns by name, so the extra columns were in fact ignored - but by a library detail, not by design.
`classify` (SPECS §10.2) already read the fitted columns (`feature_names_in_`) to build its one-row
input.

**Decision.** `EmotionClassifier.predict` selects the columns the fitted pipeline records it was fitted
on (`feature_names_in_`) from the split it is given, and predicts on those. A split may carry more
columns than the model uses; a split *missing* one of them raises a `KeyError` rather than predicting
on a guess.

**Consequences.** Any committed split can be fed to any version, so the assurance case feeds the whole
split and no longer lists the fair versions; R13 argues from the fitted pipeline itself - the columns
it was fitted on and those its feature transformer consumes - rather than from a restated policy. The
fairness guarantee is unchanged: it rests on the columns being *absent at training* (ADR-013), which is
exactly what `feature_names_in_` records. The entry points still drop the protected attributes from
every split they load, so their own code reads as the policy it applies. Predictions are identical to
before for all three versions.

---

# v1 - accurate (baseline)

## ADR-012 - v1 feature encoding: keep protected attributes, one-hot with `handle_unknown="ignore"`

- **Status:** Accepted - 2026-07-11
- **Traces:** R12, R35

**Context.** v1 is the naive baseline: it **keeps** the protected attributes and trains on them (R12).
Separately, the classify facade must stay **version-agnostic** (R35) - a user classifying free text
never supplies gender/ethnicity/age. Both constraints must be met by one feature transformer that also
serves a v1 model loaded from disk.

**Decision.** v1's transformer concatenates onto the TF-IDF block a `OneHotEncoder` with **fixed
category order** (from `PROTECTED_ATTRIBUTES`) and **`handle_unknown="ignore"`**, with `remainder="drop"`
discarding `id`/`group_id` (`src/data.py:164-180`). The `handle_unknown="ignore"` choice is
**load-bearing** for R35: `classify.py` feeds a record with only `text` set and every other column blank,
and the blank (unknown) value maps to an **all-zero one-hot block** - so a v1 model predicts from the
text alone, with no protected input ever required from the user (`src/model.py:205-228`). v2/v3 pass no
categorical columns, so their transformer is text-only.

**Consequences.** v1's accuracy edge comes from the identity columns - the point of the tutorial - while
the *same* facade serves all three versions unchanged. The fixed category order keeps the one-hot layout
deterministic (ADR-002). This encoding is exactly what ADR-013 removes for v2.

---

# v2 - fair

## ADR-013 - v2 fairness by column removal (drop the protected attributes from the data)

- **Status:** Accepted - 2026-07-11
- **Traces:** R13, R20

**Context.** v2 must be fair: identical predictions across a counterfactual group (R20), achieved by not
using the protected attributes (R13). Fairness could be pursued by in-processing (adversarial debiasing,
fairness constraints), post-processing, sample reweighting, or simply **removing the attributes from the
data**.

**Decision.** Achieve fairness by **removing the protected columns from the dataset before training**,
via the generic `Dataset.drop(*PROTECTED_ATTRIBUTES)` (`src/data.py:91`), leaving a text-only model. v3
inherits the same drop.

**Rationale.** With identity absent from both the text (ADR-001) and the features, predictions are
**invariant to identity by construction** → flip-rate 0 (R20) - the strongest and simplest guarantee. It
needs no new algorithm, no fairness hyperparameter, and reuses one generic, name-agnostic mechanism (the
same `drop` a test pins to remove only the named column), keeping v1/v2/v3 a single shared implementation
(ADR-007).

**Consequences.** Fair by construction, at an accuracy cost (rich: 0.924 → 0.907, ADR-005) - the
tutorial's central accuracy-vs-fairness tradeoff. Because the drop preserves row order, a text-only
model's counterfactual predictions still align with the full (undropped) frame used to compute the
flip-rate.

---

# v3 - gracefully failing

## ADR-014 - v3 cost-sensitive decision: calibrated convex cost-minimizing rule (p=1.5)

- **Status:** Accepted - 2026-07-11
- **Traces:** R14

**Context.** R14 requires v3's classifier to prefer near-miss over opposite-emotion errors, realized as
a cost-sensitive decision over a convex transform of the wheel-distance cost matrix. That leaves open the
*strength* of the convexity - the exponent `p` in `distance ** p` (`COST_POWER`) - the *scheme*, and
whether to *calibrate* the posteriors first. The governing constraint, found empirically on the `rich`
tier, is a hard tension: the **raw**-distance decision (`p = 1`) already minimizes expected distance, so
**v2 is already mean-distance-optimal** and cannot be beaten on mean distance. The severe-error tail
(opposite-emotion blunders) can only be shrunk by a convex cost that pulls decisions toward central
emotions - which **necessarily lowers accuracy and raises mean distance**. So `p` is not a free win to
maximize; it selects an operating point on a tradeoff frontier.

**Evidence.** Rich-tier sweep of the decision rule (posteriors sigmoid-calibrated), each `p` scored
against the v2 baseline. Flip-rate is 0.000 throughout (text-only model), so it is omitted:

| p (COST_POWER) | Accuracy | Mean distance | Severe-error rate |
|---|--:|--:|--:|
| v2 baseline | 0.907 | 0.232 | 0.051 |
| 1.0 (raw) | 0.903 | 0.229 | 0.048 |
| 1.1 | 0.886 | 0.238 | 0.042 |
| 1.25 | 0.862 | 0.253 | 0.037 |
| **1.5 (shipped)** | **0.818** | **0.289** | **0.030** |
| 1.75 | 0.771 | 0.329 | 0.024 |
| 2.0 | 0.723 | 0.376 | 0.021 |

A second rich-tier sweep fixes `p = 1.5` and varies the **calibration** method (flip-rate 0.000
throughout):

| Calibration | Accuracy | Mean distance | Severe-error rate |
|---|--:|--:|--:|
| none | 0.865 | 0.247 | 0.033 |
| **sigmoid (shipped)** | **0.818** | **0.289** | **0.030** |
| isotonic | 0.807 | 0.296 | 0.028 |

Calibration deepens the graceful-failure gain: it drops the severe-error rate from 0.033 (uncalibrated)
to 0.030, at an accuracy cost. Between the two calibrators it is a genuine tradeoff: **isotonic** reaches
a marginally lower severe-error rate (0.028 vs 0.030) but at lower accuracy (0.807 vs 0.818) and higher
mean distance (0.296 vs 0.289). **`sigmoid`** (Platt) is retained because it buys nearly all the
severe-error reduction for a smaller accuracy/mean-distance cost. `CALIBRATION_METHOD = "sigmoid"` was
previously asserted without this comparison and is not pinned by any test; this table is that missing
justification.

Two schemes were also compared. An earlier design applied the convex cost on **two fronts** -
MetaCost-style relabeling of training targets *plus* the decision rule. At `p ≥ 2` that scheme crashed
accuracy **and** raised mean distance (the relabeling corrupted training labels, a margin tuned in
raw-distance units firing far too often in squared units), and at gentler `p` the relabeling contributed
nothing over the decision rule alone. So the two-front scheme was rejected in favour of a
**decision-only** scheme.

**Decision.** Make v3 cost-sensitive through a single mechanism, toggled by one `cost_sensitive` flag
(`src/model.py`): **calibrate the posteriors** (Platt / `"sigmoid"`) and **decide** by the
cost-minimizing Bayes rule over a **convex** cost with **`COST_POWER = 1.5`** - the "strong
graceful-failure" operating point. The one flag switches on *both* calibration and the cost-minimizing
decision, which reuse the same `CV_FOLDS = 5` fold count (ADR-005). No training labels are altered; the
wrapper is baked into the fitted pipeline so it persists and the classify tool inherits it. The convex
cost prices the *decision* only - the reported metric still uses raw wheel distance.

**Consequences.**
- Severe-error rate falls ≈ **41% relative** vs v2 (0.051 → 0.030, i.e. `(0.051 − 0.030) / 0.051`) -
  v3's headline, framed honestly as a
  **tradeoff**: accuracy 0.907 → 0.818 (−9 pt) and mean distance 0.232 → 0.289 (+0.06) are its price,
  on-theme with v2 trading accuracy for fairness.
- MetaCost relabeling was removed from the codebase (dead after this decision).
- On the tiny, noisy `smoke` tier the same `p = 1.5` drives v3 accuracy sharply down (diffuse
  probabilities make the convex cost hedge hard); `smoke` is the non-canonical CI tier, so this is
  accepted.
- The README classify example was changed, because v3 now shifts some clear predictions to an adjacent
  emotion (a near-miss).
