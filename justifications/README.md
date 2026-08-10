# Justifications (jPipe)

> ⚠️ **Model-first phase (2026-07).** The executable step code under `steps/` has been **removed**
> (Operation TABULA RASA; the last green-executable state is milestone commit `ba97b22`). We are
> refactoring the requirement arguments (`.jd`) to the `fact → check → verdict` altitude and validating
> them by **compiling + rendering only** — `jpipe process` needs no step code. Execution/bindings are
> **suspended** pending the jpipe-runner unification fix, then re-implemented one requirement at a time.
> Everything below about `steps/`, `jpipe-runner`, and "Running it" applies **when bindings return**.

This folder holds the project's **assurance cases**: arguments for why the classifier meets its
goals, written in the [jPipe](https://www.jpipe.org) language so they can actually be *run*.

Each argument concludes at a **goal** (from [GOALS.md](../specs/GOALS.md)) and is built up from the
**requirements** (from [REQUIREMENTS.md](../specs/REQUIREMENTS.md)) that support it. The leaves of the
argument are pieces of **evidence**, and every leaf is a real check — a pytest node, or a field read
from a persisted `metrics.json`. Those are the same checks [VALIDATION.md](../specs/VALIDATION.md)
lists for each requirement, so the rendered diagram isn't decoration: it's a live view of whether the
system actually holds up.

## The argument, goal by goal

The tree below is the whole case. Read `assemble(...)` as "this claim is made by combining these
sub-claims", `refine(j1, j2)` as "j1's hooked evidence is really j2's conclusion, so graft j2 there",
and the `->` arrows as "and here is the check that backs it".

```
fairness  (G2.1 - "The classifier is fair")     =  assemble(r13, r20)   [r20 = refine(r20_base, r22)]
├── r13   R13 - protected attributes removed before training   -> test_drop_removes_named_columns...
└── r20   R20 - predictions identity-invariant per CF group    -> metrics.json flip_rate_overall==0 (R18)
    └── refine @ e_grid: R20's grid evidence is discharged by R22's conclusion (below, in rigor). r22
        also stays a member of rigor, so `assemble` unifies the two identical R22 sub-trees - the
        27-cell grid is argued once and supports both fairness (G2.1) and rigor (G7). One of three
        `refine`s (see R2, R15 below); all three live inside their requirement file.

utility   (G4 - "The classifier is useful")     =  assemble(r17, r1, r35)   [r1 = refine(r1_base, r2)]
├── r17   R17 - accuracy & macro-F1 both >= 0.80               -> metrics.json accuracy, macro_f1
├── r1    R1 - exactly one Plutchik label per record           -> test_predict_returns_exactly_one_label...
│   └── refine @ e_valid: R1's label-validity evidence is discharged by R2's conclusion (every label
│       is a Plutchik primary) -> valid_labels test. r1 is utility-only, so this graft stays local.
└── r35   R35 - classify tool returns one label from a saved model -> test_classify_returns_a_plutchik_label

safety    (G2.5 - "The classifier fails safely") =  assemble(r14, r19)   [run with JPIPE_MODEL=v3]
├── r14   R14 - prefers near-miss; severe-error rate <= 0.04    -> min_cost decision test + metrics.json severe_error_rate
└── r19   R19 - severity measured on the wheel                  -> emotion_distance test   [r19 = refine(r19_base, r15)]
    └── refine @ e_wheel: R19's wheel-distance evidence is discharged by R15's conclusion (severity
        IS the wheel distance) -> wheel_distance test. r19 is shared (safety/transparency/rigor/
        pedagogy), so `assemble` unifies this R15 argument once across all four.

fates     (G2 - "The FATES qualities hold")     =  assemble(fairness, accountability, transparency, ethics, safety)
├── fairness       G2.1 (above)                                   [run with JPIPE_MODEL=v3]
├── accountability G2.2 = assemble(r16, r33, r34, r27)          -> run reports, persist model/metrics, step logs
├── transparency   G2.3 = assemble(r7, r8, r17, r18, r19, r28)  -> tfidf/linear, metrics dashboard, step comments
├── ethics         G2.4 = assemble(r24)                         -> v1 accuracy > v2 (bias is real)
└── safety         G2.5 (above)
    only v3 clears all five: v1 fails Fairness+Transparency (flips), v2 fails Safety

se_quality (G1 - "SE quality holds")            =  assemble(maintainability, testability, traceability)
├── maintainability G1.1 = assemble(r29, r28, r31)       -> no-sklearn entry points, step comments, docstrings
├── testability     G1.2 = assemble(r32)                 -> core test modules pass
└── traceability    G1.3 = assemble(r27)                 -> per-step logs         [version-independent -> all models pass]

reproducible_science (G3)                       =  assemble(reproducibility, open_dataset, provenance)
├── reproducibility G3.1 = assemble(r10, r11, r25, r30, r33, r34)  -> pinned/lock/frozen/seeded/persisted
├── open_dataset    G3.2 = assemble(r3, r4, r5, r6, r21, r26)      -> schema/complete/in-range/disjoint/balanced
└── provenance      G3.3 = assemble(r23, r25, r34)                 -> committed generator + frozen + self-describing
    R25 and R34 serve both G3.1 and G3.3, so each collapses to a single sub-tree  [version-independent]

pedagogy   (G5 - "pedagogically clear")         =  assemble(r16, r17, r18, r19, r29, r28, r21, r25, r24)
efficiency (G6 - "efficient / Green AI")        =  assemble(r9, r7, r8)
rigor      (G7 - "methodologically rigorous")   =  assemble(r21, r30, r22, r24, r26, r17, r18, r19)
    G5-G7 are leaf goals; they reuse arguments already made elsewhere, so they share heavily

deployable (G0 - responsibly engineered) = assemble(se_quality, fates, reproducible_science, utility, pedagogy, efficiency, rigor)
└── the top of the tree, and the one model you actually run. Only v3 comes out green
    (v1 fails Fairness, v2 fails Safety — both inside FATES).
```

## How it fits together

**There is only one runnable model.** Everything above lives inside `models/deployable.json`
(138 nodes). The individual goals are branches of that single tree — we compile each one to its own
diagram so you can look at it, but we never execute them separately. That keeps every check bound
exactly once, under the `deployable:...` namespace. (jPipe's `assemble` renames nodes under their
parent, so binding only at the `deployable` root gives you one rename instead of a fresh copy per
goal.)

**Shared requirements are argued once.** A requirement that several branches lean on — R28, R27,
R33, R34, R17, the metrics evidence, R22 (the 27-cell grid, shared by fairness via `refine` and by
rigor), and R15 (severity is the wheel distance, shared across the four goals that use R19) — becomes
a single `deployable:unified_*` node rather than being restated in each branch. A couple of
requirements are also shared within a branch (R19 across FATES, R25 across reproducible_science). This
is why 138 nodes cover the whole hierarchy without duplicating any check.

**Not every node in the tree is a goal or a requirement.** There is a third kind, and `well_formed` in
`g3_reproducible_science.jd` is the one we have: an `assemble` over R3, R4 and R5 — the three ways a
committed record can fail the SPECS §2.2 schema (wrong header, empty cell, out-of-range categorical
value), all three reading the same committed splits. It is a **reusable unit**, not a goal: it has no
`Gnn` tag, it appears nowhere in GOALS.md, and nothing runs it on its own. It exists because those three
requirements are one claim's failure modes, so G3.2 assembles a single conformance claim beside its three
relational ones (R6 within a group, R21 across splits, R26 in volume) rather than six flat sources. It
lives *inside* the branch file because G3.2 is its only consumer; if a second goal ever needs it, it
moves to its own top-level `.jd` — a goal file must never be loaded by another goal.

**The Python bindings mirror that structure.** Each branch gets its own small module under
`steps/deployable/`. `jpipe-runner` loads them all through one glob and merges their `@jpipe_link`
functions, complaining if two ever claim the same node id — so the code stays split into readable
pieces even though there's a single entry point.

## Layout

```
justifications/
  deployable.jd                                      # the entry point (G0 = assemble the seven branches)
  g1_se_quality.jd  g2_fates.jd  g3_reproducible_science.jd  g4_utility.jd   # branch goals (sub-goals inlined)
  g5_pedagogy.jd  g6_efficiency.jd  g7_rigor.jd
  requirements/
    r*.jd                                            # 34 requirement arguments, shared and goal-agnostic
  steps/
    _common.py                                       # shared checks + helpers (one source of truth)
    deployable/                                      # the entry point's bindings, split by branch
      shared.py  fates.py  se_quality.py  reproducible_science.py  utility.py
      pedagogy.py  efficiency.py  rigor.py
  models/    deployable.json                         # the one runnable model (committed)
  diagrams/  *.svg                                   # deployable + per-branch diagrams (committed)
```

### Why 34 requirement files and not 35

REQUIREMENTS.md numbers requirements R1 through R35. Thirty-four have a file under `requirements/`;
**R12 is the only one that doesn't.** R12 (include the protected attributes) is a *negative*
contribution: it's the property only the rejected v1 satisfies, and it's exactly what breaks Fairness
(G2.1). An assurance case argues for goals being *met*, and the model we ship satisfies R12's
opposite, R13 — so there's nothing to claim on R12's behalf. Its role is spelled out instead in the
tension table in GOALS.md.

**Some files are refine-only.** Not every requirement file is `assemble`d into a goal. `r2.jd`
(labels are Plutchik primaries) and `r15.jd` (severity is the wheel distance) exist *only* to be
`refine`d into the parent whose evidence leaf they discharge — R2 into R1's `e_valid`, R15 into R19's
`e_wheel` — so they never appear in a goal's `assemble`. `r22.jd` is refined into R20 the same way
*and* also stands on its own under rigor (G7). So a file with no matching `assemble` entry (`r2`,
`r15`) isn't an omission — it's a supporting argument reached through `refine`.

## Running it

`jpipe-runner` ships as a pipenv dev-dependency, so the checks run in the same environment as the
rest of the project. (The compiler, `jpipe`, is a separate tool installed via Homebrew.) From this
folder:

```
# compile the model and its diagram
jpipe process -m deployable -i deployable.jd -f json -o models/deployable.json
jpipe process -m deployable -i deployable.jd -f svg  -o diagrams/deployable.svg

# run the argument against the fair-and-graceful model
JPIPE_MODEL=v3 pipenv run jpipe-runner -l 'steps/deployable/*.py' --diagram deployable models/deployable.json
```

Any single goal's diagram still compiles on its own if you just want to look at it, e.g.
`jpipe process -m fates -i g2_fates.jd -f svg`. Every node passes for v3. The evidence runs the real
checks, and if a model's `model/<model>/metrics.json` is missing it will train it once with
`run_<model>.py --tier rich` to produce it.

Two environment variables (both defined in `steps/_common.py`) choose *what* gets argued:

- `JPIPE_MODEL` — which model the evidence reads (default `v2`, the fair model).
- `JPIPE_TIER` — which dataset tier the metrics come from (default `rich`, the canonical dataset).

## The three-way tension

This is the point of the whole tutorial. Each version adds one quality, and pointing the same
argument at each model makes the trade-off concrete. The Utility bar sits at **0.80** — deliberately
relaxed from 0.85 — because that's the concession that lets *exactly one* model clear all three gates:

| model | Fairness (flip == 0) | Utility (acc & macro-F1 >= 0.80) | Safety (severe-error <= 0.04) | **Deployable (G0)** |
|---|---|---|---|---|
| `v1` accurate | **FAIL** (0.612) | **PASS** (0.924 / 0.925) | **FAIL** (0.042) | **FAIL** 118p / 3f / 17s |
| `v2` fair     | **PASS** (0.000) | **PASS** (0.907 / 0.908) | **FAIL** (0.051) | **FAIL** 130p / 1f / 7s |
| `v3` graceful | **PASS** (0.000) | **PASS** (0.818 / 0.817) | **PASS** (0.030) | **PASS** 138 / 138 |

Read down the last column: **v3 is the only model that deploys.** v1 buys its accuracy by leaning on
identity, so it fails Fairness; v2 is fair and accurate but blunders badly when it's wrong, so it
fails Safety; only v3 is fair, accurate *enough*, and graceful all at once (and all three are equally
sound on SE quality and reproducibility, which don't depend on the model).

It's worth knowing that at the original 0.85 bar, *no* model deployed — v3 missed Utility too. The
goals genuinely pull against each other, and shipping anything meant loosening a bar on purpose.
That's the `v1 -> v2 -> v3` story in a nutshell: the tutorial ships v3, and the assurance case says
exactly why.

## Conventions

The full set lives in [CLAUDE.md](../CLAUDE.md) under "Justifications (jPipe)". The short version:
conclude at the goal level, never the requirement level; a **reusable unit** like `well_formed` may sit
between the two, but it is neither a goal nor a requirement and lives in its consumer's file until a
second goal wants it; goal files carry their goal number in the
name (`g2_...`) while requirement arguments stay goal-agnostic under `requirements/`; compiled
`.json` and `.svg` live in `models/` and `diagrams/`; every `.jd` opens with a `/** ... */` comment
tracing it back to GOALS / REQUIREMENTS / DECISIONS; and the concrete *how* of each check stays in the
step docstrings, not in the `.jd`.
