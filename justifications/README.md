# Justifications (jPipe)

This folder holds the project's **assurance cases**: arguments for why the classifier meets its
goals, written in the [jPipe](https://www.jpipe.org) language so they can actually be *run*.

Each argument concludes at a **goal** (from [GOALS.md](../specs/GOALS.md)) and is built up from the
**requirements** (from [REQUIREMENTS.md](../specs/REQUIREMENTS.md)) that support it. Every argument
is `fact → check → verdict`: the leaves name artifacts that simply exist — the committed
`Pipfile.lock`, the source under `src/`, the report a run prints — a strategy above each renders the
judgement, and a sub-conclusion states the verdict. Every one of those reads the repository for
real, so the rendered diagram isn't decoration: it's a live view of whether the system holds up.

Each justification compiles to its **own runnable model**, so a single requirement or a whole goal
can be executed on its own (`make run-r13`, `make run-g6_efficiency`); `deployable` is the complete
one. 254 nodes, 42 models, and one step library shared across all of them.

## The argument, goal by goal

The tree below is the whole case. Read `assemble(...)` as "this claim is made by combining these
sub-claims", `refine(j1, j2)` as "j1's hooked evidence is really j2's conclusion, so graft j2 there",
and the `->` arrows as "and here is the check that backs it".

```
fairness  (G2.1 - "The classifier is fair")     =  assemble(r13, r20, r18)   [r20 = refine(r20_base, r22)]
├── r13   R13 - protected attributes removed before training   -> the columns the version trains on
├── r18   R18 - the flip-rate is reported, and correct         -> known-answer groups + the report lines
└── r20   R20 - predictions identity-invariant per CF group    -> flip-rate over the probe == 0
    └── refine @ e_grid: R20's grid evidence is discharged by R22's conclusion (below, in rigor). r22
        also stays a member of rigor, so `assemble` unifies the two identical R22 sub-trees - the
        27-cell grid is argued once and supports both fairness (G2.1) and rigor (G7). One of three
        `refine`s (see R2, R15 below); all three live inside their requirement file.

utility   (G4 - "The classifier is useful")     =  assemble(r1, r7, r8, r17, r35)   [r1 = refine(r1_base, r2)]
├── r1    R1 - exactly one Plutchik label per record           -> prediction count vs input row count
│   └── refine @ e_valid: R1's label-validity evidence is discharged by R2's conclusion (every label
│       is a Plutchik primary) -> the predicted label set vs the eight. r1 is utility-only, so this
│       graft stays local.
├── r7    R7 - deterministic, interpretable text features      -> the fitted TF-IDF step's params + vocabulary
├── r8    R8 - an interpretable linear model, one score/emotion -> the innermost estimator's family + coef_ rows
├── r17   R17 - accuracy & macro-F1 both >= 0.80               -> known-answer scores + the reported numbers
└── r35   R35 - classify returns one label from a saved model  -> classify.py's load call + what it returns

safety    (G2.5 - "The classifier fails safely") =  assemble(r14, r19)
├── r14   R14 - prefers near-miss over opposite errors          -> the rule on a split posterior; v3's severe rate vs v2's
└── r19   R19 - severity measured on the wheel                  -> known-answer distances + the report lines
    └── refine @ e_wheel: R19's wheel-distance evidence is discharged by R15's conclusion (severity
        IS the wheel distance) -> distance() vs the closed form, and the cost matrix vs distance().
        r19 is shared (safety/transparency/rigor/pedagogy), so `assemble` unifies this R15 argument
        once across all four.

fates     (G2 - "The FATES qualities hold")     =  assemble(fairness, accountability, transparency, ethics, safety)
├── fairness       G2.1 (above)                                 -> the only branch that separates the versions
├── accountability G2.2 = assemble(r16, r33, r34, r27)          -> run reports, persist model/metrics, step logs
├── transparency   G2.3 = assemble(r7, r8, r17, r18, r19, r28)  -> tfidf/linear, metrics dashboard, stage markers
├── ethics         G2.4 = assemble(r24)                         -> the generator biases identity only; v1 acc > v2
└── safety         G2.5 (above)
    v1 fails here, on R13's two legs and R20's flip-rate - and nowhere else in the whole case.

se_quality (G1 - "SE quality holds")            =  assemble(maintainability, testability, traceability)
├── maintainability G1.1 = assemble(r29, r28, r31)       -> entry points import only src/, stage markers, docstrings
├── testability     G1.2 = assemble(r32)                 -> every load-bearing unit has a test naming it
└── traceability    G1.3 = assemble(r27)                 -> a run's step records vs its stage markers

reproducible_science (G3)                       =  assemble(reproducibility, open_dataset, provenance)
├── reproducibility G3.1 = assemble(r10, r11, r25, r30, r33, r34)  -> pinned/lock/frozen/seeded/persisted
├── open_dataset    G3.2 = assemble(well_formed, r6, r21, r26)     -> schema/complete/in-range/disjoint/balanced
└── provenance      G3.3 = assemble(r23, r25, r34)                 -> committed generator + frozen + self-describing
    R25 and R34 serve both G3.1 and G3.3, so each collapses to a single sub-tree

pedagogy   (G5 - "pedagogically clear")         =  assemble(r16, r17, r18, r19, r29, r28, r21, r25, r24)
efficiency (G6 - "efficient / Green AI")        =  assemble(r9, r7, r8)
rigor      (G7 - "methodologically rigorous")   =  assemble(r21, r30, r22, r24, r26, r17, r18, r19)
    G5-G7 are leaf goals; they reuse arguments already made elsewhere, so they share heavily

deployable (G0 - responsibly engineered) = assemble(se_quality, fates, reproducible_science, utility, pedagogy, efficiency, rigor)
└── the top of the tree, and the complete argument. v2 and v3 come out green at 254/254;
    v1 fails, on three nodes inside Fairness. See "The three-way tension" below.
```

## How it fits together

**Every justification is runnable; `deployable` is the complete one.** Each `.jd` compiles to its
own `models/*.json` — 34 requirements, 7 goals, and the root — so you can run exactly the argument
you are working on. The composed `deployable.json` holds 254 nodes; a requirement's own model holds
three to seventeen.

**Shared requirements are argued once.** A requirement that several branches lean on — R28, R27,
R33, R34, R17, the metrics evidence, R22 (the 27-cell grid, shared by fairness via `refine` and by
rigor), and R15 (severity is the wheel distance, shared across the four goals that use R19) — collapses
into a single node when the branches are assembled, rather than being restated in each. A couple of
requirements are also shared within a branch (R19 across FATES, R25 across reproducible_science). This
is why 254 nodes cover the whole hierarchy without duplicating any check.

**Not every node in the tree is a goal or a requirement.** There is a third kind, and `well_formed` in
`g3_reproducible_science.jd` is the one we have: an `assemble` over R3, R4 and R5 — the three ways a
committed record can fail the SPECS §2.2 schema (wrong header, empty cell, out-of-range categorical
value), all three reading the same committed splits. It is a **reusable unit**, not a goal: it has no
`Gnn` tag, it appears nowhere in GOALS.md, and nothing runs it on its own. It exists because those three
requirements are one claim's failure modes, so G3.2 assembles a single conformance claim beside its three
relational ones (R6 within a group, R21 across splits, R26 in volume) rather than six flat sources. It
lives *inside* the branch file because G3.2 is its only consumer; if a second goal ever needs it, it
moves to its own top-level `.jd` — a goal file must never be loaded by another goal.

**The Python bindings split where the corpus actually splits: facts are shared, checks are not.**
Nine artifacts are cited by more than one requirement — the entry points by seven of them — while
*no* strategy label is ever shared. So `steps/bindings/facts.py` holds every fact, one function per
artifact, and each `steps/bindings/rNN.py` holds only that requirement's checks.

**A shared fact names every requirement that cites it.** Its step lists one id per citing
requirement, in the language of that requirement's own `.jd`, and declares the files it reads:

```python
@evidence(
    "r16:e_entry", "r25:e_entry", "r27:e_entry", "r28:e", "r29:e_entry", "r30:e_entry",
    "r33:e_entry",
    observes={"entry_points": "../../../run_v*.py"},
    produces=["entry_points"],
)
def fact_entry_points(entry_points: list[Path]) -> Outcome:
    """[fact] The run_v*.py entry points."""
    return Pass(entry_points=repo.texts(entry_points))
```

That is what keeps the models independently runnable: `make run-r16` executes a model whose node is
literally `r16:e_entry`, so a fact carrying only one of the seven ids would leave the other six
requirements unrunnable. In the composed model every id names the one unified node: the runner
resolves an id against a node's id *and all of its aliases*. In a requirement's own model the ids of
the other six name nothing, and are left out. Note that the three `refine` files declare
`rNN_base`, so their ids read `r19_base:e_report`.

**One step, one node.** All of a step's ids must name the same node. Two artifacts that look alike
but stay separate nodes get a step each: R23 and R24 both read `data/generate.py`, and R14 and R24
both read per-version `metrics.json` files, but their labels differ, so jPipe keeps them apart. Their
steps share their code in `steps/lib/repo.py` instead.

**Nothing binds a positional id.** jPipe unifies a node reached by several paths into
`deployable:unified_N`, where `N` renumbers whenever the corpus changes. The hand-written steps never
name one; `make validate` checks, for every model, that every evidence and strategy has exactly one
step and that every value a check consumes is produced by a step below it.

**The evidence declares what it reads.** Each fact lists its files in `observes`, relative to
`facts.py` (`../../../` is the repository root). The runner hands them in, records each one's SHA-256
in its report, and fails the evidence without calling it when one is missing, so a report says
exactly which artifacts the verdict stands on. A fact that imports a module (the loader, the wheel,
the fixtures) also checks that it came from the file it declares.

**The strategies that combine verdicts are bound structurally.** A requirement's top strategy stands
over sub-conclusions, not evidence, and so does every `assemble` — 47 of them in `deployable`. They
carry no check of their own, and the runner already sinks a failed leg by SKIP before their code
could run, so `steps/bindings/structural.py` binds them all in one loop over every compiled model,
each node once.
Sub-conclusions are left unbound entirely: an unbound one passes when its legs do and is skipped
when a leg below it fails, which is exactly the behaviour wanted.

## Layout

```
justifications/
  deployable.jd                                      # the entry point (G0 = assemble the seven branches)
  g1_se_quality.jd  g2_fates.jd  g3_reproducible_science.jd  g4_utility.jd   # branch goals (sub-goals inlined)
  g5_pedagogy.jd  g6_efficiency.jd  g7_rigor.jd
  requirements/
    r*.jd                                            # 34 requirement arguments, shared and goal-agnostic
  steps/
    lib/                                             # imported, never loaded by the runner
      repo.py                                        #   the repository's artifacts, read from the paths a fact observes
      observables.py                                 #   the installed environment, observed like a file
      graph.py                                       #   reading a compiled model as a graph
      schema.py  report.py  fixtures.py              #   the SPECS references the checks confront
    bindings/                                        # loaded by the runner: -l 'steps/bindings/*.py'
      facts.py                                       #   every fact, one per artifact
      structural.py                                  #   the combining strategies, bound in one loop
      r1.py ... r35.py                               #   each requirement's checks
  models/    *.json                                  # one runnable model per .jd (committed)
  diagrams/  *.svg                                   # one diagram per .jd (committed)
```

`lib/` sits outside the glob deliberately: a module loaded both by `import` and by the runner's
file loader becomes two distinct module objects, which would declare its steps twice.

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

`jpipe-runner` 4 ships as a pipenv dev-dependency, so the checks run in the same environment as
the rest of the project. The compiler, `jpipe` 4, is a separate tool installed via Homebrew or apt.
Everything goes through the Makefile, from this folder:

```
make models                  # compile every .jd to its own runnable models/*.json
make diagrams                # render every .jd to diagrams/*.svg

make train                   # train v1, v2 and v3 at JPIPE_TIER, if anything changed
make run-r13                 # run one requirement
make run-g6_efficiency       # run one goal
make run                     # run the complete argument (= run-deployable)

make validate                # dry-run the step library against all 42 models, --strict
make check                   # the jpipe compile gate over every .jd
```

A `.jd` compiles to its diagram and its model together, and the refine files' extra prerequisites
are read from their `load` lines. The runner is called with `--jobs auto`, so the steps the argument
does not order run side by side; the step library is written for it - no step patches a shared
module (R25 exercises a private copy of the loader), the classify facade runs in a child process,
and every deferred import of `src`, pandas or scikit-learn goes through one lock (`repo.module`).

Two environment variables (both read in `steps/lib/repo.py`) choose *what* gets argued:

- `JPIPE_MODEL` — which model the evidence reads (default `v2`).
- `JPIPE_TIER` — which dataset tier it reads (default `rich`, the canonical dataset). `smoke` keeps
  an iteration cheap.

The evidence runs the real checks, but it never trains. `make train` runs each `run_vN.py` at
`JPIPE_TIER` and keeps what the run left under `../model/<version>/`: `pipeline.joblib`,
`metrics.json` and `predictions.json`, and beside them the report it printed (`report.txt`) and the trace it logged
(`trace.log`). It retrains a version only when the content of its entry point, `src/`, the tier's
data or the lock changed, or the tier itself did - `.trained` records the digests a run was made
from, so a checkout that merely touches a file retrains nothing - or when one of its artifacts is
missing or was rewritten by a run by hand. The three versions train side by side (about 15 s for all
three at the rich tier on a multi-core machine), and every `run-*` target depends on it. The facts observe those files, and refuse a `metrics.json` that records another version or
tier. Each version's artifacts come from one run, and no step writes a file another step reads: the
two facts that run the pipeline themselves (R25, the CSV digests across a smoke run of each entry point, and
R30, two smoke runs of each entry point compared label by label) run it in child processes whose `model/`
is a scratch folder, through `EMOTION_MODEL_DIR` (SPECS §10.1). Nothing here shells
out to `pytest` — the assurance case reads the repository itself, so it stands on the artifacts
rather than on the test suite's verdicts.

## The three-way tension

This is the point of the whole tutorial. Each version adds one quality, and pointing the same
argument at each model makes the trade-off concrete. `JPIPE_MODEL=v1 make run` and read what fails.

Measured on the rich tier:

| model | accuracy / macro-F1 | flip-rate | mean distance | severe-error | **`make run`** |
|---|---|---|---|---|---|
| `v1` accurate | 0.924 / 0.925 | **0.613** | 0.187 | 0.042 | **FAIL** — 238p / 3f / 13s |
| `v2` fair     | 0.907 / 0.908 | 0.000 | 0.232 | 0.051 | **PASS** — 254 / 254 |
| `v3` graceful | 0.818 / 0.816 | 0.000 | 0.289 | **0.030** | **PASS** — 254 / 254 |

Under `v1` exactly three nodes fail, and they are the right three:

```
strategy<deployable:fates:fairness:r13:s_cols>            FAIL   the protected columns are still there
strategy<deployable:fates:fairness:r13:s_feats>           FAIL   so the feature space is not text-only
strategy<deployable:fates:fairness:r20:r20_base:s_flip>   FAIL   so predictions flip across a group
```

Utility passes for v1 — `make run-g4_utility` is 40/40 — while FATES loses those three. That is the
accuracy-versus-fairness tension as a thing you run: v1 buys its accuracy by leaning on identity,
and the argument says so, at the node.

> **v2 and v3 both deploy under the current argument.** The safety leg (R14) is written as a
> *comparison* — "v3 makes fewer severe errors than the cost-neutral v2" (`r14.jd`, `sc_rate`) —
> rather than as a bar on the version under argument, so it holds whichever version is being run.
> An earlier draft of this file described a 0.04 severe-error gate that separated v2 from v3; the
> `fact → check → verdict` refactor replaced it with the comparison, and no gate on the running
> version took its place. Whether G0 should distinguish v2 from v3, and how, is an open question
> about the *argument*, not about the bindings.

## Conventions

The full set lives in [CLAUDE.md](../CLAUDE.md) under "Justifications (jPipe)". The short version:
conclude at the goal level, never the requirement level; a **reusable unit** like `well_formed` may sit
between the two, but it is neither a goal nor a requirement and lives in its consumer's file until a
second goal wants it; goal files carry their goal number in the
name (`g2_...`) while requirement arguments stay goal-agnostic under `requirements/`; compiled
`.json` and `.svg` live in `models/` and `diagrams/`; every `.jd` opens with a `/** ... */` comment
tracing it back to GOALS / REQUIREMENTS / DECISIONS; and the concrete *how* of each check stays in the
step docstrings, not in the `.jd`.

For the bindings: a fact surfaces an artifact, declares the files it reads in `observes`, and judges
nothing; a check judges and reads nothing else; every step returns `Pass(...)` or `Fail("why")`; facts
live in `facts.py` and name every citing requirement among their ids; checks live in their
requirement's module, prefixed with it (`r13_s_cols`). The references a check confronts an artifact with — the schema, the
denylists, the metric expectations — are restated in `steps/lib/`, not imported from `src/` or
`tests/`: an argument that read its reference out of the implementation would let a change to the
code redefine what the code is held to.
