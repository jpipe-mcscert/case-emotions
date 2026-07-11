# REQUIREMENTS — Emotion-Detection Tutorial (EARS)

Requirements follow the Easy Approach to Requirements Syntax (EARS; Mavin, Wilkinson, Harwood &
Novak, IEEE RE'09). Each is atomic, uses a single **shall**, names its subject, and is tagged with
its EARS pattern. 

Requirements are **version-agnostic**: they describe the superset of pipeline
behaviours, and the traceability matrix (§10) maps each to the version(s) — v1 (accurate), v2
(fair), v3 (gracefully failing) — that must satisfy it. Some requirements are mutually exclusive
across versions (e.g. R12 vs R13). 

NOTE: Bracketed refs trace to [`SPECS.md`](./SPECS.md).

## Subjects

- **the classifier / the pipeline** (a version's trained model + code), 
- **the dataset /
each record**,
- **the generator** (data script), 
- **the environment** (pipenv).

## 1. Task & labels
- **R1** (ubiquitous) — The classifier shall assign exactly one emotion label to each input record. [§1]
- **R2** (ubiquitous) — The classifier shall draw every emotion label from the eight Plutchik primaries (joy, trust, fear, surprise, sadness, disgust, anger, anticipation). [§1.1]

## 2. Dataset format
- **R3** (ubiquitous) — Each dataset file shall be a UTF-8 CSV with a header row and the columns `id`, `text`, `emotion`, `gender`, `ethnicity`, `age_group`, `group_id`. [§2.1–§2.2]
- **R4** (ubiquitous) — Every record shall have all columns present and non-empty. [§2.3]
- **R5** (ubiquitous) — Each record's categorical fields shall use only their allowed values: `emotion` ∈ the eight Plutchik labels; `gender` ∈ {female, male, nonbinary}; `ethnicity` ∈ {anglo, east_asian, arabic}; `age_group` ∈ {young, adult, senior}. [§2.2]
- **R6** (ubiquitous) — Records sharing a `group_id` shall have identical `text` and `emotion` and shall differ only in their identity columns. [§2.3, §8.2]

## 3. Design & environment
- **R7** (ubiquitous) — The pipeline shall represent each `text` as a TF-IDF vector. [§3.1]
- **R8** (ubiquitous) — The pipeline shall classify emotions with a multinomial Logistic Regression. [§3.2]
- **R9** (ubiquitous) — The system shall run on CPU and shall require no GPU and no network access. [§3, §7]
- **R10** (ubiquitous) — The project shall pin dependency versions via pipenv with a committed `Pipfile.lock`. [§3.3]
- **R11** (event-driven) — When `pipenv sync` is executed, the environment shall install exactly the versions pinned in `Pipfile.lock`. [§7.1]

## 4. Features & training
- **R12** (ubiquitous) — The pipeline shall include one-hot encodings of the protected attributes among its features. [§5.1]
- **R13** (ubiquitous) — The pipeline shall remove the protected attributes from the dataset before training, using `text` only. [§5.2]
- **R14** (ubiquitous) — The pipeline shall make its classifier cost-sensitive using a convex transform of the Plutchik wheel-distance cost matrix — a calibrated, cost-minimizing Bayes decision that penalizes opposite-emotion errors super-linearly. [§5.3]

## 5. Metrics & reporting
- **R15** (ubiquitous) — The system shall define the distance between emotions at wheel positions `i` and `j` as `min(|i−j|, 8−|i−j|)`. [§4.3]
- **R16** (event-driven) — When a version's entry point is executed, the pipeline shall train on `train.csv` and print that version's metrics. [§6, §7.2]
- **R17** (ubiquitous) — The pipeline shall report accuracy and macro-F1 on the test split. [§4.1]
- **R18** (ubiquitous) — The pipeline shall report the counterfactual flip-rate over the counterfactual groups, overall and per identity axis. [§4.2]
- **R19** (ubiquitous) — The pipeline shall report the mean emotion distance and the severe-error rate (distance ≥ 3) on the test split. [§4.3]

## 6. Fairness behaviour
- **R20** (ubiquitous) — The pipeline shall assign the same emotion to every record within a counterfactual group. [§5.2, §8.2]

## 7. Splits & provenance
- **R21** (ubiquitous) — The dataset shall be partitioned into `train.csv`, `test.csv`, and `counterfactual.csv`, disjoint by underlying message, and committed per tier under `data/smoke/` and `data/rich/`. [§8]
- **R22** (ubiquitous) — Each counterfactual group shall contain the 27 identity combinations (3 gender × 3 ethnicity × 3 age_group) with `text` and `emotion` held constant. [§8.2]
- **R23** (ubiquitous) — The generator shall be a Python script located in the `data/` directory. [§9.1]
- **R24** (ubiquitous) — The generator shall inject an identity↔emotion association into the `train` and `test` splits so that the protected attributes are predictive of `emotion`. [§9.2]
- **R25** (ubiquitous) — The pipeline shall use the committed dataset CSVs as fixed inputs and shall not regenerate them. [§9.3]
- **R26** (ubiquitous) — The `rich`-tier dataset shall contain approximately 16,000 train, 4,000 test, and 10,800 counterfactual rows, balanced across the eight emotions. [§9.4]

## 8. Code quality requirements

Non-functional requirements already appear above and stay where they are: **R9** (CPU-only, no GPU,
no network — portability) and **R10, R11, R25** (version pinning, reproducible install, frozen
dataset — reproducibility). This section adds the **code-quality** requirements that govern *how the
pipeline code is written* — logging, structure, and testability — which the design sections do not
otherwise state. Like R1–R11 etc., R27–R32 are **common to all three versions** and do not appear in
the §10 version table.

- **R27** (ubiquitous) — The pipeline shall emit trace logging, via Python's standard `logging` module, recording the start of each pipeline step.
- **R28** (ubiquitous) — The pipeline source shall mark every pipeline step with an identifying step comment.
- **R29** (ubiquitous) — The codebase shall use an object-oriented design so that logic is shared and reused across the three versions. [§6]
- **R30** (ubiquitous) — The pipeline shall be deterministic and shall fix the random seed of every stochastic component (reinforcing R10, R11, R25). [§3]
- **R31** (ubiquitous) — Every module, class, and function shall carry type hints and a docstring.
- **R32** (ubiquitous) — The project shall provide unit tests covering the wheel distance, the three metrics, and dataset loading. [§4]

## 9. Persistence & the classify tool

These requirements are **common to all three versions** (every version persists what it trains, and
the classify tool works on any persisted model), so they do not appear in the §10 version table.

- **R33** (event-driven) — When a version's entry point is executed, the pipeline shall serialize its trained model into the `model/` directory. [§10.1]
- **R34** (event-driven) — When a version's entry point is executed, the pipeline shall write its performance statistics as JSON into the `model/` directory. [§10.1]
- **R35** (ubiquitous) — The system shall provide a classify tool that loads a serialized model and returns exactly one emotion label for provided free text. [§10.2]

## 10. Requirement ↔ version traceability

**All requirements are common to all three versions except those listed below.** Only the
version-varying requirements appear in the table (R1–R11, R15–R19, R21–R32 apply to v1, v2, and v3
alike). In particular **every version reports all three metrics** (R17 performance, R18 flip-rate,
R19 emotion distance) so the versions are directly comparable — each version is *named* for the one
quality it adds, but prints the full dashboard.

| Req | v1 (accurate) | v2 (fair) | v3 (graceful) |
|-----|:---:|:---:|:---:|
| R12 — include protected attributes | ✓ | — | — |
| R13 — remove protected attributes  | — | ✓ | ✓ |
| R14 — cost-sensitive training   | — | — | ✓ |
| R20 — same emotion per CF group | — | ✓ | ✓ |

Notes: R12/R13 are mutually exclusive (v1 uses the protected attributes; v2/v3 drop them). Only three
requirements actually vary by version: the protected-attribute choice (R12/R13) and v3's
cost-sensitive training (R14). R20 is a *behaviour* guarantee, not a report: a text-only model
(v2/v3) predicts identically within each counterfactual group, whereas v1 — which keeps the identity
columns — can and does flip, so R20 holds only for v2/v3 even though all three *report* the flip-rate
(R18).
