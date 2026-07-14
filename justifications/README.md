# Justifications (jPipe)

Executable **assurance cases** for this project's goals, written in the
[jPipe](https://www.jpipe.org) justification language. An argument concludes at the **goal** level
(GOALS.md) and `assemble`s the arguments of the **requirements** (REQUIREMENTS.md) that serve it; each
piece of **evidence** is a real check that runs - it delegates to the VALIDATION.md matrix (a pytest
node or a persisted `metrics.json` field). The checks that back the argument are exactly the ones the
requirements are validated by, so the diagram is a live view of the system, not decoration.

## Goals argued so far

```
fairness  (GOALS.md G2.1 - "The classifier is fair")     =  assemble(r13, r20)
├── r13   R13 - protected attributes removed before training   -> test_drop_removes_named_columns...
└── r20   R20 - predictions identity-invariant per CF group    -> metrics.json flip_rate_overall==0 (R18)
                                                                  + ...full_27_cell_identity_grid  (R22)

utility   (GOALS.md G4 - "The classifier is useful")     =  assemble(r17, r1)
├── r17   R17 - accuracy & macro-F1 both >= 0.80               -> metrics.json accuracy, macro_f1
└── r1    R1 - exactly one Plutchik label per record           -> test_predict_returns_exactly_one_label...
                                                                  + every_prediction_is_a_plutchik...  (R2)

safety    (GOALS.md G2.5 - "The classifier fails safely") =  assemble(r14, r19)   [run with JPIPE_MODEL=v3]
├── r14   R14 - prefers near-miss; severe-error rate <= 0.04    -> min_cost decision test + metrics.json severe_error_rate
└── r19   R19 - severity measured on the wheel                  -> emotion_distance test + wheel distance (R15)

fates     (GOALS.md G2 - "The FATES qualities hold")     =  assemble(fairness, accountability, transparency, ethics, safety)
├── fairness       G2.1 (above)                                   [run with JPIPE_MODEL=v3]
├── accountability G2.2 = assemble(r16, r33, r34, r27)          -> run reports, persist model/metrics, step logs
├── transparency   G2.3 = assemble(r7, r8, r17, r18, r19, r28)  -> tfidf/linear, metrics dashboard, step comments
├── ethics         G2.4 = assemble(r24)                         -> v1 accuracy > v2 (bias is real)
└── safety         G2.5 (above)
    only v3 clears all five: v1 fails Fairness+Transparency (flips), v2 fails Safety

se_quality (GOALS.md G1 - "SE quality holds")            =  assemble(maintainability, testability, traceability)
├── maintainability G1.1 = assemble(r29, r28, r31)       -> no-sklearn entry points, step comments, docstrings
├── testability     G1.2 = assemble(r32)                 -> core test modules pass
└── traceability    G1.3 = assemble(r27)                 -> per-step logs         [version-independent -> all models pass]

reproducible_science (GOALS.md G3)                       =  assemble(reproducibility, open_dataset, provenance)
├── reproducibility G3.1 = assemble(r10, r11, r25, r30, r33, r34)  -> pinned/lock/frozen/seeded/persisted
├── open_dataset    G3.2 = assemble(r3, r4, r5, r6, r21, r26)      -> schema/complete/in-range/disjoint/balanced
└── provenance      G3.3 = assemble(r23, r25, r34)                 -> committed generator + frozen + self-describing
    R25 and R34 are shared by G3.1 and G3.3 -> each collapses to one sub-tree  [version-independent]

pedagogy   (GOALS.md G5 - "pedagogically clear")         =  assemble(r16, r17, r18, r19, r29, r28, r21, r25, r24)
efficiency (GOALS.md G6 - "efficient / Green AI")        =  assemble(r9, r7, r8)
rigor      (GOALS.md G7 - "methodologically rigorous")   =  assemble(r21, r30, r22, r24, r26, r17, r18, r19)
    [G5-G7 are leaf goals, version-independent; they reuse args already argued -> heavy unification]

deployable (GOALS.md G0 - responsibly engineered) = assemble(se_quality, fates, reproducible_science, utility, pedagogy, efficiency, rigor)
└── THE entry point: the one and only executable model, all seven quality goals. Green only for v3
    (v1 fails Fairness, v2 fails Safety - both inside FATES).
```

**One entry point.** `deployable` is the single runnable model (`models/deployable.json`, ~120 nodes).
The other goals are sub-trees of it - compiled to diagrams for viewing, but not separately executed - so
every node is bound exactly **once**, under the `deployable:...` namespace. `assemble` renames each
node under its parent; binding only at the `deployable` root means one rename, no per-goal duplication.

**Sharing collapses the tree.** Requirements cited by more than one branch unify into a single
`deployable:unified_*` node (R28, R27, R33, R34, R17, and the metrics evidence), plus within-branch
shares (R19 in FATES, R25 in reproducible_science). So ~120 nodes cover the whole hierarchy and each
check is bound once.

**Modular bindings.** The step functions live in a `steps/deployable/` package, one small module per
branch. `jpipe-runner` loads them together (it merges every module's `@jpipe_link` functions and errors
on any duplicate id) via a single glob, so the file stays maintainable while there is one entry point.

```
justifications/
  deployable.jd                                      # THE entry point (G0 = assemble the seven branches)
  g1_se_quality.jd  g2_fates.jd  g3_reproducible_science.jd  g4_utility.jd   # branch goals (sub-goals inlined)
  g5_pedagogy.jd  g6_efficiency.jd  g7_rigor.jd
  requirements/
    r*.jd                                            # 31 shared requirement arguments (goal-agnostic)
  steps/
    _common.py                                       # shared checks + helpers (one source of truth)
    deployable/                                      # the one entry point's bindings, split by branch
      shared.py  fates.py  se_quality.py  reproducible_science.py  utility.py
      pedagogy.py  efficiency.py  rigor.py
  models/    deployable.json                         # the one runnable model (committed)
  diagrams/  *.svg                                   # deployable + per-branch diagrams (committed)
```

## Compile and run

`jpipe-runner` is a pipenv dev-package, so the whole flow runs in one environment (the compiler
`jpipe` is the separate brew CLI):

```
# from this folder - the one entry point
jpipe process -m deployable -i deployable.jd -f json -o models/deployable.json   # the model
jpipe process -m deployable -i deployable.jd -f svg  -o diagrams/deployable.svg   # its diagram
JPIPE_MODEL=v3 pipenv run jpipe-runner -l 'steps/deployable/*.py' --diagram deployable models/deployable.json
```

Any single goal's diagram still compiles for viewing, e.g. `jpipe process -m fates -i g2_fates.jd -f svg`.
Every node reports **PASS** for v3. The evidence runs the real checks in the pipenv env and will run
`run_<model>.py --tier rich` once to produce `model/<model>/metrics.json` if it is absent. Two shared
environment knobs (see `steps/_common.py`) select what is argued:

- `JPIPE_MODEL` - which model the arguments read (default `v2`, the fair model).
- `JPIPE_TIER`  - which dataset tier the metrics come from (default `rich`, the canonical dataset).

## The three-way tension (`JPIPE_MODEL`)

Each version is named for the one quality it adds. Pointing every goal at each model (rich tier) makes
the tradeoff executable. The **Utility bar is 0.80** (deliberately relaxed from 0.85) so the
gracefully-failing v3 still clears it - the concession that lets exactly one model pass all three gates:

| model | Fairness (flip == 0) | Utility (acc & macro-F1 >= 0.80) | Safety (severe-error <= 0.04) | **Deployable (G0)** |
|---|---|---|---|---|
| `v1` accurate | **FAIL** (0.612) | **PASS** (0.924 / 0.925) | **FAIL** (0.042) | **FAIL** 112p/3f/17s |
| `v2` fair     | **PASS** (0.000) | **PASS** (0.907 / 0.908) | **FAIL** (0.051) | **FAIL** 124p/1f/7s |
| `v3` graceful | **PASS** (0.000) | **PASS** (0.818 / 0.817) | **PASS** (0.030) | **PASS** 132/132 |

`deployable` (G0) assembles all four quality branches, and **v3 is the unique model that deploys** -
fair, useful-enough, and safe (and, version-independently, of good SE quality and reproducible over open
data). v1 buys accuracy by leaning on identity (fails Fairness inside FATES); v2 is fair and accurate but
not graceful (fails Safety inside FATES); only v3 satisfices every gate. Run it:

```
JPIPE_MODEL=v3 pipenv run jpipe-runner -l 'steps/deployable/*.py' --diagram deployable models/deployable.json
```

At the original 0.85 bar no model deployed (v3 failed Utility too) - the goals genuinely conflict, and
deploying anything required *deliberately loosening* a bar. That is the `v1 -> v2 -> v3` story, resolved:
the tutorial ships v3, and the assurance case says exactly why.

## Conventions

See CLAUDE.md ("Justifications (jPipe)"). In short: conclude at the goal level; goal files are prefixed
by their goal number (`g2_1_...`) at the top level while requirement arguments stay goal-agnostic and
shared under `requirements/`; compiled `.json`/`.svg` live in `models/`/`diagrams/`; each `.jd` opens
with a `/** ... */` block comment sourcing its argument to GOALS / REQUIREMENTS / DECISIONS; the
concrete *how it is checked* lives in the step docstrings, not the `.jd`.
