# DECISIONS — Architecture Decision Records

This log records the **design and implementation decisions** behind the pipeline — *why* a particular
value, algorithm, or data design was chosen — as lightweight **Architecture Decision Records** (ADRs;
Michael Nygard, 2011). It complements [`REQUIREMENTS.md`](./REQUIREMENTS.md): the requirements say
*what is testable*, and this file records *why the implementation realizes them the way it does*.

**Traceability is one-directional: DECISIONS → REQUIREMENTS.** Each record's **Traces** field names the
requirement(s) (`Rnn`, defined in [`REQUIREMENTS.md`](./REQUIREMENTS.md)) that the decision realizes.
`REQUIREMENTS.md` stays agnostic of design decisions — it never points back here. Records cite
**requirements only**, never spec sections: a requirement is the stable anchor, and a decision realizes
a requirement. Records are append-only; supersede a decision with a new record rather than rewriting an
old one.

**Record template:**

```
## ADR-NNN — <title>
- **Status:** Accepted — YYYY-MM-DD
- **Traces:** Rnn (, Rnn …)
- **Context:** the forces / problem.
- **Evidence:** data behind the call (tables where relevant).
- **Decision:** what was chosen.
- **Consequences:** tradeoffs and what changed as a result.
```

## Index

| ADR | Title | Traces | Status |
|-----|-------|--------|--------|
| [ADR-001](#adr-001--v3-cost-exponent-and-scheme-p15-decision-only-sigmoid-calibrated) | v3 cost exponent & scheme (p=1.5, decision-only, sigmoid-calibrated) | R14 | Accepted |
| [ADR-002](#adr-002--select-logistic-regression-c-by-cross-validation-not-a-fixed-c) | Select Logistic-Regression `C` by cross-validation (not a fixed `C`) | R8 | Accepted |
| [ADR-003](#adr-003--dataset-design-identity-neutral-show-dont-tell-text-bias-only-in-metadata) | Dataset design: identity-neutral "show-don't-tell" text; bias only in metadata | R24, R23 | Accepted |
| [ADR-004](#adr-004--tf-idf-as-the-text-feature-representation) | TF-IDF as the text feature representation | R7 | Accepted |
| [ADR-005](#adr-005--multinomial-logistic-regression-as-the-classifier) | Multinomial Logistic Regression as the classifier | R8 | Accepted |
| [ADR-006](#adr-006--pipenv-with-a-committed-pipfilelock-for-a-reproducible-environment) | pipenv + committed `Pipfile.lock` for a reproducible environment | R10, R11 | Accepted |
| [ADR-007](#adr-007--object-oriented-shared-design-mechanism-in-src-policy-in-run_vnpy) | Object-oriented shared design (mechanism in `src/`, policy in `run_vN.py`) | R29 | Accepted |
| [ADR-008](#adr-008--stdlib-logging-for-per-step-traceability) | stdlib `logging` for per-step traceability | R27 | Accepted |
| [ADR-009](#adr-009--code-legibility-numbered-step-comments--type-hints--docstrings) | Code legibility: numbered step comments + type hints + docstrings | R28, R31 | Accepted |
| [ADR-010](#adr-010--pytest-unit-tests-for-the-load-bearing-logic) | pytest unit tests for the load-bearing logic | R32 | Accepted |
| [ADR-011](#adr-011--artifact-formats--layout-utf-8-csv-tiered-split-dirs-joblibjson-persistence) | Artifact formats & layout: UTF-8 CSV, tiered split dirs, joblib/JSON persistence | R3, R21, R33, R34 | Accepted |

---

## ADR-001 — v3 cost exponent and scheme (p=1.5, decision-only, sigmoid-calibrated)

- **Status:** Accepted — 2026-07-11
- **Traces:** R14

**Context.** R14 requires v3's classifier to be cost-sensitive over a convex transform of the
wheel-distance cost matrix, so opposite-emotion mistakes cost more than near-misses. That leaves the
*strength* of the convexity — the exponent `p` in `distance ** p` — and the exact scheme open. The
governing constraint, found empirically on the `rich` tier, is a hard tension: the **raw**-distance
decision (`p = 1`) already minimizes expected distance, so **v2 is already mean-distance-optimal** and
cannot be beaten on mean distance. The severe-error tail (opposite-emotion blunders) can only be
shrunk by a convex cost that pulls decisions toward central emotions — which **necessarily lowers
accuracy and raises mean distance**. So `p` is not a free win to maximize; it selects an operating
point on a tradeoff frontier.

**Evidence.** Rich-tier sweep of the decision rule only (posteriors sigmoid-calibrated), each `p`
scored against the v2 baseline. Flip-rate is 0.000 throughout (text-only model), so it is omitted:

| p (COST_POWER) | Accuracy | Mean distance | Severe-error rate |
|---|--:|--:|--:|
| v2 baseline | 0.890 | 0.271 | 0.061 |
| 1.0 (raw) | 0.886 | 0.272 | 0.058 |
| 1.1 | 0.870 | 0.280 | 0.052 |
| 1.25 | 0.845 | 0.298 | 0.049 |
| **1.5 (shipped)** | **0.800** | **0.330** | **0.038** |
| 1.75 | 0.746 | 0.379 | 0.032 |
| 2.0 | 0.689 | 0.430 | 0.027 |

Two schemes were compared. An earlier design applied the convex cost on **two fronts** — MetaCost-style
relabeling of training targets *plus* the decision rule. At `p ≥ 2` that scheme crashed accuracy **and**
raised mean distance (the relabeling corrupted training labels, a margin tuned in raw-distance units
firing far too often in squared units), and at gentler `p` the relabeling contributed nothing over the
decision rule alone. So the two-front scheme was rejected in favour of a **decision-only** scheme.

**Decision.** Make v3 cost-sensitive through a single mechanism: **calibrate the posteriors** (Platt /
`"sigmoid"`) and **decide** by the cost-minimizing Bayes rule over a **convex** cost with **`COST_POWER
= 1.5`** — the "strong graceful-failure" operating point. No training labels are altered; the wrapper is
baked into the fitted pipeline so it persists and the classify tool inherits it. The convex cost prices
the *decision* only — the reported metric still uses raw wheel distance.

**Consequences.**
- Severe-error rate falls ≈ **38%** vs v2 (0.061 → 0.038) — v3's headline, framed honestly as a
  **tradeoff**: accuracy 0.890 → 0.800 (−9 pt) and mean distance 0.271 → 0.330 (+0.06) are its price,
  on-theme with v2 trading accuracy for fairness.
- MetaCost relabeling was removed from the codebase (dead after this decision).
- On the tiny, noisy `smoke` tier the same `p = 1.5` drives v3 accuracy down to ≈ 0.49 (diffuse
  probabilities make the convex cost hedge hard); `smoke` is the non-canonical CI tier, so this is
  accepted.
- The README classify example was changed, because v3 now shifts some clear predictions to an adjacent
  emotion (a near-miss).

---

## ADR-002 — Select Logistic-Regression `C` by cross-validation (not a fixed `C`)

- **Status:** Accepted — 2026-07-11
- **Traces:** R8

Sits under [ADR-005](#adr-005--multinomial-logistic-regression-as-the-classifier) (which chooses
Logistic Regression to realize R8); this record fixes only that classifier's `C`.

**Context.** R8 asks for an interpretable linear classifier; ADR-005 realizes it as a multinomial
Logistic Regression, which leaves its inverse-regularization strength `C` open. scikit-learn's default `C = 1.0` over-regularizes this task's
**mixed** feature space: the dense one-hot protected-attribute columns (value 1.0) swamp the many tiny
TF-IDF weights under the shared L2 penalty, so the model underfits the text. Concretely, v1 (which keeps
the protected attributes, R12) then fails to exploit them and does **not** out-perform the text-only v2
(R13) — which would collapse the tutorial's central premise that v1 buys accuracy by leaning on identity.

**Decision.** Choose `C` by 5-fold cross-validation (`LogisticRegressionCV`) over a shared grid
`C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)`, using the **same** grid and folds for every version
so v1/v2/v3 stay comparable.

**Consequences.** v1 selects `C = 30` and exploits the identity columns, restoring the intended gap
(rich: v1 accuracy 0.914 > v2 0.890). Determinism is preserved: the folds are unshuffled
`StratifiedKFold`, so selection is reproducible (R30). Every version pays one CV search at train time —
negligible on CPU.

---

## ADR-003 — Dataset design: identity-neutral "show-don't-tell" text; bias only in metadata

- **Status:** Accepted — 2026-07-11
- **Traces:** R24, R23 (also underpins R20)

**Context.** R24 requires the generator to inject an identity↔emotion association so the protected
attributes are predictive of `emotion`, and R23 requires the dataset to come from a committed,
re-runnable generator that ships with the repository. For that signal to teach the intended lesson, two things must
hold at once: (a) the free-text `text` must carry **no** identity cue and must not **name** its emotion,
so a text-only model (v2/v3) cannot cheat on either; and (b) the identity↔emotion association must live
**only** in the metadata columns, so it is v1 — which reads those columns — that gains the accuracy.

**Decision.** The generator is a single Python script committed at `data/generate.py` (realizing R23 —
Python and the `data/` location keep it self-contained and re-runnable with the rest of the stack). It
writes **identity-neutral, indirect** text — a
`NEUTRALITY_BLOCKLIST` strips identity cues, and "show-don't-tell" is enforced by an `EMOTION_TELLS`
per-emotion blocklist with `names_its_emotion()` at generation and a `_check_indirect()` validator that
aborts the run if an emotion word slips through. The identity↔emotion association is a **synthetic,
metadata-only** bias injected by `BiasAssigner` at strength `BIAS_STRENGTH = 0.7` — deliberately *not*
real-world stereotypes. The counterfactual split carries no bias (every group is the full uniform 27-cell
identity grid).

**Consequences.** Because `text` is identity-neutral, a text-only model gives identical predictions
across a counterfactual group → **flip-rate 0 by construction** (this is what makes R20 hold for v2/v3).
Because the emotion signal in the metadata is real, v1 exploits it and out-performs v2 — the measurable
v1 > v2 gap the tutorial is built on. The synthetic bias is arbitrary by design, so the tutorial
demonstrates the *mechanism* of identity leakage without encoding a real stereotype.

---

## ADR-004 — TF-IDF as the text feature representation

- **Status:** Accepted — 2026-07-11
- **Traces:** R7

**Context.** R7 requires a deterministic, interpretable, CPU-only numeric feature vector derived from
each message's words. Several representations could satisfy it (bag-of-words counts, hashing, learned
embeddings), trading off interpretability, cost, and whether they need a GPU or a large pretrained
corpus.

**Decision.** Represent each `text` as a **TF-IDF** vector (`sklearn.feature_extraction.text.TfidfVectorizer`).
It assumes no structure in the text, up-weights discriminative terms, is fully deterministic and
inspectable (each dimension is a term weight), and needs no GPU or external corpus — the classical
vector-space model for text classification. **scikit-learn** is the toolkit: it provides the canonical
`TfidfVectorizer` and a `Pipeline` to compose the stages, so **Python** is the implementation language
(this choice is shared with ADR-005 and ADR-006).

**Sources.** Salton & Buckley, *Term-weighting approaches in automatic text retrieval* (1988);
Sebastiani, *Machine learning in automated text categorization*, ACM Computing Surveys (2002).

**Consequences.** Features stay human-readable and align with the linear model's weights, keeping the
whole pipeline transparent (R7, R8). No pretrained assets, so the tutorial remains self-contained and
runs on CPU in seconds (R9). The one-hot protected-attribute block (v1, R12) is concatenated onto this
TF-IDF vector.

---

## ADR-005 — Multinomial Logistic Regression as the classifier

- **Status:** Accepted — 2026-07-11
- **Traces:** R8

**Context.** R8 requires an interpretable linear model that yields a per-emotion score. The candidates
that fit a CPU-only, deterministic, transparent tutorial are linear (logistic regression, linear SVM,
naive Bayes); heavier neural/transformer classifiers are ruled out by R9 and the transparency goal.

**Decision.** Classify the feature vectors with a **multinomial Logistic Regression**
(`sklearn.linear_model`, L-BFGS solver, multinomial for multiclass). It is a strong, cheap,
interpretable baseline whose per-class weights are directly readable, and it produces calibrated-able
posteriors that v3's cost-sensitive decision (ADR-001) builds on. Its regularization
strength `C` is selected per [ADR-002](#adr-002--select-logistic-regression-c-by-cross-validation-not-a-fixed-c).

**Sources.** Sebastiani, *Machine learning in automated text categorization*, ACM Computing Surveys
(2002); Genkin, Lewis & Madigan, *Large-Scale Bayesian Logistic Regression for Text Categorization*,
Technometrics (2007).

**Consequences.** Linear weights over TF-IDF terms make predictions inspectable (R8). The model is
deterministic given a fixed solver and seed (R30) and trains in seconds on CPU (R9). Because it exposes
per-class probabilities, v3 can wrap it in a calibrated cost-minimizing decision without changing the
model or the features.

---

## ADR-006 — pipenv with a committed `Pipfile.lock` for a reproducible environment

- **Status:** Accepted — 2026-07-11
- **Traces:** R10, R11

**Context.** R10 requires dependencies pinned to exact versions and R11 requires the environment to be
reconstructible to exactly those versions from a committed lock. Python offers several ways to do this
(pip + `requirements.txt` with hashes, poetry, conda, pipenv).

**Decision.** Manage the environment with **pipenv**: a `Pipfile` declares the dependencies and the
Python version, and a committed **`Pipfile.lock`** pins exact, hashed versions. `pipenv sync` installs
precisely the locked versions (R10, R11).

**Consequences.** Anyone re-running the tutorial gets the identical dependency set, so results
reproduce (R10, R11). The lock is a committed artifact, versioned alongside the frozen data (R25). No
change to the pipeline code — this is purely an environment decision.

---

## ADR-007 — Object-oriented shared design (mechanism in `src/`, policy in `run_vN.py`)

- **Status:** Accepted — 2026-07-11
- **Traces:** R29

**Context.** R29 requires the three versions to share one implementation with no logic duplicated
across entry points — v1/v2/v3 differ only by policy (which columns, whether the decision is
cost-sensitive). The risk is copy-pasted `run_vN.py` scripts that drift apart.

**Decision.** Put **all mechanism in object-oriented `src/` modules** (`Dataset`, the model/feature
classes, `metrics`, `wheel`, `ModelStore`) and keep each `run_vN.py` **thin** — it only configures its
version and prints metrics. v2/v3 call the generic `Dataset.drop(*PROTECTED_ATTRIBUTES)`; v3 additionally
flips the cost-sensitive flag.

**Consequences.** A change lands in one place and all three versions inherit it (R29); the versions
stay directly comparable because only their configuration differs. Duplicated logic across entry points
is treated as a defect to be pushed down into `src/`.

---

## ADR-008 — stdlib `logging` for per-step traceability

- **Status:** Accepted — 2026-07-11
- **Traces:** R27

**Context.** R27 requires a traceable record of each pipeline step's start so a run can be followed and
diagnosed. Options range from bare `print`, to the standard library `logging`, to a third-party logging
framework.

**Decision.** Use Python's **standard `logging` module** — a module-level `logger =
logging.getLogger(__name__)` per module, at a configurable level, logging the start of each pipeline
step. `print` is reserved for the final metrics report only.

**Consequences.** Runs are traceable at a configurable verbosity with no added dependency (R9, R27).
Keeping tracing out of `print` leaves the metrics report clean and machine-scrapeable.

---

## ADR-009 — Code legibility: numbered step comments + type hints + docstrings

- **Status:** Accepted — 2026-07-11
- **Traces:** R28, R31

**Context.** R28 requires the pipeline's ordered stages to be identifiable in the source and R31
requires every module, class, and function to be self-documenting. Both are legibility properties with
many possible conventions.

**Decision.** Adopt two conventions: **numbered step comments** marking each stage so a pipeline reads
top-to-bottom as its stages (`# Step 1 — load dataset`, `# Step 2 — build features`, …), and **type
hints plus a docstring on every module, class, and function**.

**Consequences.** The pipeline's structure is visible without running it, and signatures document
themselves (R28, R31). The conventions are enforced by review rather than tooling in this tutorial.

---

## ADR-010 — pytest unit tests for the load-bearing logic

- **Status:** Accepted — 2026-07-11
- **Traces:** R32

**Context.** R32 requires the load-bearing logic — the wheel distance, the three metrics, and dataset
loading — to be covered by automated tests, so a regression is caught mechanically rather than by
inspection.

**Decision.** Provide a **pytest** suite under `tests/` covering `wheel.distance`, the three metrics
(`accuracy_f1`, `flip_rate`, `emotion_distance`), and dataset loading / feature-space construction.
Tests run via `pipenv run pytest`.

**Consequences.** The pure functions the whole pipeline depends on are verified in isolation (R32),
and the suite runs in seconds on CPU (R9). Tests are the executable check behind R15's definition and
the metrics R17–R19.

---

## ADR-011 — Artifact formats & layout: UTF-8 CSV, tiered split dirs, joblib/JSON persistence

- **Status:** Accepted — 2026-07-11
- **Traces:** R3, R21, R33, R34

**Context.** R3 fixes the dataset schema, R21 the three disjoint splits committed as fixed inputs, and
R33/R34 the persistence of a trained model and its metrics — but each leaves the concrete *format and
on-disk layout* open.

**Decision.** Serialize the dataset as **UTF-8 CSV** (the columns of R3), committed per tier under
`data/smoke/` and `data/rich/` — a small `smoke` tier for CI and the canonical `rich` tier (R21, R26).
Persist each run's fitted pipeline as **`pipeline.joblib`** and its statistics as **`metrics.json`**
(self-describing: version + tier) under `model/<version>/`; `model/` is generated, not committed
(R33, R34).

**Consequences.** CSV keeps the data open and diffable (R3); joblib round-trips the whole scikit-learn
pipeline so a model reloads without retraining and reproduces predictions exactly (R30); JSON metrics
are self-describing and machine-readable. The tiered layout lets a run pick one tier's three files
without touching the pipeline code.
