# GOALS — Goal Model

This is the **intentional** layer of the project: *why* we want the behaviours the pipeline exhibits.
Where [`REQUIREMENTS.md`](./REQUIREMENTS.md) says *what must hold* (testably), this file records the
higher-level **goals** those requirements serve, and how each requirement **contributes** to them.

The model follows the goal-oriented tradition of requirements engineering — goal refinement (KAOS; van
Lamsweerde, *Requirements Engineering: From System Goals to UML Models to Software Specifications*,
2009) and, for qualities, the **soft-goal / contribution** model of the NFR framework (Chung, Nixon, Yu
& Mylopoulos, *Non-Functional Requirements in Software Engineering*, 2000) and i\* (Yu, RE'97). Most
goals here are **soft goals**: qualities that are *satisficed* (met to a degree), never absolutely
achieved, and often in **tension** with one another — which is the whole point of this tutorial.

**Traceability is one-directional: GOALS → REQUIREMENTS.** Each goal names the requirement(s) (`Rnn`,
defined in [`REQUIREMENTS.md`](./REQUIREMENTS.md)) that operationalize it. `REQUIREMENTS.md` stays
**agnostic** of goals — it never points back here — so it remains the stable hub, referenced from above
(goals) and below (decisions). This file cites **requirements only**.

## Legend — contribution links

A requirement *contributes* to a goal with a polarity (i\*/NFR):

| Link | Meaning |
|---|---|
| `++` | **Makes** — largely satisfies the goal |
| `+` | **Helps** — positive contribution |
| `−` | **Hurts** — negative contribution (a conflict) |
| `−−` | **Breaks** — largely denies the goal |

A single requirement may `+` one goal and `−` another — those opposing links are the **goal conflicts**
the three pipeline versions resolve differently (see the last section).

## Goal hierarchy

Root goal **G0 — "Responsible AI engineering, by example"**: *a self-contained, CPU-only tutorial that
demonstrates responsible AI engineering by building the same emotion classifier three ways (v1 → v2 →
v3) and making the accuracy ↔ fairness ↔ graceful-failure tradeoff observable.* It **AND-refines** into
eight goals (all must be served):

```mermaid
flowchart LR
    G0(["G0 · Responsible AI engineering, by example"])
    G1(["G1 · SE quality"])
    G2(["G2 · FATES for AI"])
    G3(["G3 · Reproducible science & open data"])
    G4(["G4 · Utility"])
    G5(["G5 · Pedagogical clarity"])
    G6(["G6 · Efficiency / Green AI"])
    G7(["G7 · Methodological rigor"])
    G0 --> G1 & G2 & G3 & G4 & G5 & G6 & G7

    G1 --> G11(["G1.1 · Maintainability & reuse"])
    G1 --> G12(["G1.2 · Testability"])
    G1 --> G13(["G1.3 · Traceability & analyzability"])

    G2 --> G21(["G2.1 · Fairness"])
    G2 --> G22(["G2.2 · Accountability"])
    G2 --> G23(["G2.3 · Transparency"])
    G2 --> G24(["G2.4 · Ethics"])
    G2 --> G25(["G2.5 · Safety"])

    G3 --> G31(["G3.1 · Reproducibility"])
    G3 --> G32(["G3.2 · Open dataset"])
    G3 --> G33(["G3.3 · Provenance"])

    classDef soft fill:#eef4ff,stroke:#4062bb;
    class G0,G1,G2,G3,G4,G5,G6,G7,G11,G12,G13,G21,G22,G23,G24,G25,G31,G32,G33 soft;
```

## Goals & their requirements

Each goal is described in prose; a **traceability table** at the end of every subsection then maps it to
the contributing requirements — **one row per requirement, grouped under its goal** (the goal's title is
shown once, on the group's first row), with the requirement's title and its contribution polarity
(`+` helps, `−` hurts; a `−` marks an intentional conflict, explained in the final section).

### G1 — Software-engineering quality
The code is built to be lived with — read, changed, and trusted over time.

**G1.1 Maintainability & reuse.** The three versions share a single implementation: a version is a thin
configuration over common mechanisms, never a fork. Consistent naming, type hints, docstrings, and
numbered step comments keep the pipeline legible, so a change lands in one place.

**G1.2 Testability.** The load-bearing logic — the wheel distance, the three metrics, and dataset
loading — is covered by unit tests, so a regression is caught mechanically rather than by inspection.

**G1.3 Traceability & analyzability.** Each pipeline step announces itself in the logs, so a run can be
followed and diagnosed after the fact. The specification chain (goals → requirements → decisions) makes
the *why* behind the code as traceable as the code itself.

| Goal | Requirement | Title | Contribution |
|---|---|---|:--:|
| **G1.1 · Maintainability & reuse** | R29 | Single shared implementation | + |
| | R28 | Legible pipeline stages | + |
| | R31 | Self-documenting code | + |
| **G1.2 · Testability** | R32 | Core logic under automated tests | + |
| **G1.3 · Traceability & analyzability** | R27 | Per-step traceability | + |

### G2 — FATES for AI (Fairness, Accountability, Transparency, Ethics, Safety)
The responsible-AI qualities the tutorial exists to exercise.

**G2.1 Fairness.** A person described identically except for a protected attribute should receive the
same prediction. v2/v3 secure this by removing the identity columns so the model *cannot* use them,
while the 27-cell counterfactual grid and the flip-rate make any residual sensitivity measurable. v1
deliberately keeps those columns and so violates the goal — the very failure the tutorial exposes.

**G2.2 Accountability.** Every run is answerable for what it did: it prints its metrics and persists both
the trained model and a self-describing metrics record, so results can be reproduced and audited rather
than taken on trust.

**G2.3 Transparency.** The model is inspectable by construction — TF-IDF features and linear
Logistic-Regression weights, no black box — and every version reports the same full metric dashboard, so
nothing hides behind a single headline number.

**G2.4 Ethics.** The identity↔emotion association the tutorial depends on is a synthetic, arbitrary
construct, deliberately *not* a real-world stereotype. The lesson demonstrates the *mechanism* of
identity leakage without encoding or endorsing a real prejudice.

**G2.5 Safety.** When the model is wrong it should fail *safely* — a near-miss on the wheel, not an
opposite-emotion blunder. v3's cost-sensitive decision pursues this; the wheel distance defines the harm
gradient and the severe-error rate measures the dangerous tail.

| Goal | Requirement | Title | Contribution |
|---|---|---|:--:|
| **G2.1 · Fairness** | R13 | Remove protected attributes | + |
| | R20 | Same emotion per counterfactual group | + |
| | R22 | 27-cell counterfactual group | + |
| | R18 | Report counterfactual flip-rate | + |
| | R12 | Include protected attributes | − |
| **G2.2 · Accountability** | R16 | Run trains & prints metrics | + |
| | R33 | Persist trained model | + |
| | R34 | Persist metrics record | + |
| | R27 | Per-step traceability | + |
| **G2.3 · Transparency** | R7 | Interpretable text features | + |
| | R8 | Interpretable linear classifier | + |
| | R17 | Report accuracy & macro-F1 | + |
| | R18 | Report counterfactual flip-rate | + |
| | R19 | Report distance & severe-error rate | + |
| | R28 | Legible pipeline stages | + |
| **G2.4 · Ethics** | R24 | Inject identity↔emotion bias | + |
| **G2.5 · Safety** | R14 | Prefer near-miss over opposite errors | + |
| | R19 | Report distance & severe-error rate | + |
| | R15 | Error severity as wheel distance | + |

### G3 — Reproducible science & open data
Science others can re-run, over data others can inspect.

**G3.1 Reproducibility.** Anyone can re-run the experiment and obtain the same numbers: dependencies are
pinned, the dataset is frozen, every stochastic component is seeded, and each run persists its model and
metrics.

**G3.2 Open dataset.** The data is a plain, fully-specified CSV committed in the repository, balanced
across the eight emotions and documented in volume — open to inspection, reuse, and critique.

**G3.3 Provenance.** The origin of the data is on the record: the generator is a committed script, the
CSVs are the frozen artifact it produced, and each metrics file names the version and tier it came from.

| Goal | Requirement | Title | Contribution |
|---|---|---|:--:|
| **G3.1 · Reproducibility** | R10 | Pinned dependencies | + |
| | R11 | Exact environment from lock | + |
| | R25 | Frozen dataset, no regeneration | + |
| | R30 | Determinism / fixed seeds | + |
| | R33 | Persist trained model | + |
| | R34 | Persist metrics record | + |
| **G3.2 · Open dataset** | R3 | Dataset column schema | + |
| | R4 | All columns present & non-empty | + |
| | R5 | Allowed categorical values | + |
| | R6 | group_id shares text & emotion | + |
| | R21 | Disjoint committed splits | + |
| | R26 | Rich-tier volume, balanced | + |
| **G3.3 · Provenance** | R23 | Committed re-runnable generator | + |
| | R25 | Frozen dataset, no regeneration | + |
| | R34 | Persist metrics record | + |

### G4 — Utility (predictive performance)
The baseline machine-learning objective: the classifier should actually be good at its job — assign one
of the eight Plutchik emotions, and do so accurately. This is the quality a naive model maximizes, and
the one that fairness (R13) and safety (R14) knowingly trade against — so the table records those two as
*hurting* contributions.

| Goal | Requirement | Title | Contribution |
|---|---|---|:--:|
| **G4 · Utility** | R1 | Single label per record | + |
| | R2 | Labels from 8 Plutchik primaries | + |
| | R7 | Interpretable text features | + |
| | R8 | Interpretable linear classifier | + |
| | R17 | Report accuracy & macro-F1 | + |
| | R35 | Classify tool over saved model | + |
| | R13 | Remove protected attributes | − |
| | R14 | Prefer near-miss over opposite errors | − |

### G5 — Pedagogical clarity
The artifact exists to teach, so the v1 → v2 → v3 story must be legible and the versions directly
comparable. Every version prints all three metrics over the *same* committed data and shares one
implementation, so only the intended policy differs between them — and the injected bias is precisely
what makes the accuracy-versus-fairness tension visible at all.

| Goal | Requirement | Title | Contribution |
|---|---|---|:--:|
| **G5 · Pedagogical clarity** | R16 | Run trains & prints metrics | + |
| | R17 | Report accuracy & macro-F1 | + |
| | R18 | Report counterfactual flip-rate | + |
| | R19 | Report distance & severe-error rate | + |
| | R29 | Single shared implementation | + |
| | R28 | Legible pipeline stages | + |
| | R21 | Disjoint committed splits | + |
| | R25 | Frozen dataset, no regeneration | + |
| | R24 | Inject identity↔emotion bias | + |

### G6 — Efficiency / Green AI
The tutorial must run anywhere, cheaply. It is CPU-only with no GPU and no network, and its lightweight
TF-IDF + linear model trains in seconds on a laptop or CI runner (cf. Schwartz et al., *Green AI*, 2019).

| Goal | Requirement | Title | Contribution |
|---|---|---|:--:|
| **G6 · Efficiency / Green AI** | R9 | CPU-only, no GPU/network | + |
| | R7 | Interpretable text features | + |
| | R8 | Interpretable linear classifier | + |

### G7 — Methodological rigor
The evaluation must be scientifically valid, not gamed. Splits are disjoint by underlying message, so
there is no train/test leakage; runs are deterministic; the counterfactual grid isolates identity
*sensitivity* from *predictiveness*; and the reported distance is the *raw* wheel distance even though v3
optimizes a convex cost — so the headline number cannot be inflated by the training objective.

| Goal | Requirement | Title | Contribution |
|---|---|---|:--:|
| **G7 · Methodological rigor** | R21 | Disjoint committed splits (no leakage) | + |
| | R30 | Determinism / fixed seeds | + |
| | R22 | 27-cell counterfactual group | + |
| | R24 | Inject identity↔emotion bias | + |
| | R26 | Rich-tier volume, balanced | + |
| | R17 | Report accuracy & macro-F1 | + |
| | R18 | Report counterfactual flip-rate | + |
| | R19 | Report distance & severe-error rate | + |

## Conflicts & the v1 → v2 → v3 tradeoff

The tutorial exists to make **goal conflicts** concrete. Three requirements each `+` one goal and `−`
another; the three versions are three different **satisficing points** over exactly these conflicts.

```mermaid
flowchart LR
    R12["R12 · keep protected attrs  (v1)"]
    R13["R13 · drop protected attrs  (v2, v3)"]
    R14["R14 · prefer near-miss errors  (v3)"]
    R24["R24 · inject identity↔emotion bias  (data)"]

    G4(["G4 · Utility"])
    G21(["G2.1 · Fairness"])
    G25(["G2.5 · Safety"])
    G5(["G5 · Pedagogical clarity"])

    R12 -->|"+"| G4
    R12 -->|"−"| G21
    R13 -->|"+"| G21
    R13 -->|"−"| G4
    R14 -->|"+"| G25
    R14 -->|"−"| G4
    R24 -->|"+"| G5
    R24 -->|"−"| G21

    classDef soft fill:#eef4ff,stroke:#4062bb;
    classDef req fill:#fff7e6,stroke:#b7791f;
    class G4,G21,G25,G5 soft;
    class R12,R13,R14,R24 req;
    linkStyle 1,3,5,7 stroke:#c0392b,color:#c0392b,stroke-width:2px;
```

| Conflict | `+` helps | `−` hurts | Resolved by |
|---|---|---|---|
| **Utility × Fairness** | R12 → G4 · R13 → G2.1 | R12 → G2.1 · R13 → G4 | **v1** takes R12 (accurate, unfair); **v2/v3** take R13 (fair, less accurate) |
| **Utility × Safety** | R14 → G2.5 | R14 → G4 | **v3** takes R14 (safer failures, lower accuracy); v2 does not |
| **Ethics/Pedagogy × Fairness** | R24 → G2.4, G5 | R24 → G2.1 | the injected bias is *needed* to teach the lesson, and is *exactly* the hazard that makes v1 unfair |

So the progression reads, in goal terms:
- **v1 — accurate**: maximizes **G4 Utility** by taking R12, at the cost of **G2.1 Fairness**.
- **v2 — fair**: recovers **G2.1 Fairness** via R13, conceding some **G4 Utility**.
- **v3 — gracefully failing**: adds **G2.5 Safety** via R14, conceding a little more **G4 Utility**.

Every version still serves G1, G3, G5, G6, G7 in full — those goals do not vary across versions; only
the Utility / Fairness / Safety balance moves.
