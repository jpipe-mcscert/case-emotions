# CLAUDE.md

Guidance for writing code in this repository. The authoritative specification is
[SPECS.md](./specs/SPECS.md); the higher-level goals are modelled in [GOALS.md](./specs/GOALS.md); the
testable requirements are in [REQUIREMENTS.md](./specs/REQUIREMENTS.md); design decisions and their
rationale are recorded as ADRs in [DECISIONS.md](./specs/DECISIONS.md); how each requirement is
validated (method + evidence) is in [VALIDATION.md](./specs/VALIDATION.md). GOALS, SPECS, DECISIONS,
and VALIDATION all trace **one-way into requirements** - keep `REQUIREMENTS.md` a stable hub, agnostic
of all four (it references nothing). SPECS is *purely descriptive* (how it is built); every *why* lives in DECISIONS.
When code and these documents disagree, the documents win - update them deliberately, not silently.

## Project overview

A self-contained, **CPU-only** emotion-detection tutorial: single-label classification of free-text
messages into the **8 Plutchik primary emotions**. The point is three *progressive* pipeline
versions over the **same committed dataset**, each named for one quality it adds:

- **v1 - accurate**: TF-IDF(`text`) ⊕ one-hot protected attributes → accurate but unfair.
- **v2 - fair**: drop the protected attributes from the data (text only) → counterfactual flip-rate ≈ 0.
- **v3 - gracefully failing**: v2 features, made cost-sensitive by a calibrated, convex
  cost-minimizing decision → lower **severe-error rate**, traded for some accuracy and higher mean
  distance (v2 is already mean-distance-optimal, so graceful failure has a price).

**Every version reports all three metrics** (accuracy/macro-F1, flip-rate, emotion distance) so the
versions are directly comparable - the story is watching those numbers move across v1 → v2 → v3, and
that v1 wins on accuracy *only* by leaning on protected attributes (its flip-rate is high).

## Technology stack (locked - see SPECS §3)

Do **not** substitute heavier ML; these choices are the point.

- **Python**, version pinned in `Pipfile`, managed by **pipenv** with a committed `Pipfile.lock`.
- **scikit-learn**: `TfidfVectorizer` + `LogisticRegression`, composed via `Pipeline`.
- **Text representation**: TF-IDF. **Classifier**: multinomial Logistic Regression (linear).
- **Constraints**: CPU-only, **no GPU, no network**, deterministic. No transformers / neural models.

## Code structure (SPECS §6)

```
src/
├── __init__.py
├── data.py       # load dataset CSV(s); generic column drop; build the feature matrix (TF-IDF ⊕ one-hot protected attributes)
├── wheel.py      # emotion order, distance(a, b), and the 8×8 wheel-distance cost matrix
├── model.py      # build & train TF-IDF + LogisticRegression (features follow the columns present); cost-sensitive option
├── metrics.py    # accuracy_f1, flip_rate, emotion_distance - the three metrics of §4
run_v1.py         # entry point - accurate baseline
run_v2.py         # entry point - fair
run_v3.py         # entry point - gracefully failing
data/             # generation script + committed dataset CSVs
Pipfile, Pipfile.lock
tests/            # pytest suite (see R32)
```

**Rule:** shared modules under `src/` hold *all* logic. Each `run_vN.py` is thin - it only
configures its version (feature set, training scheme) and prints that version's metrics. All three
read the same committed CSVs, so the versions are directly comparable.

## Coding conventions

Each convention maps to a requirement in [REQUIREMENTS.md](./specs/REQUIREMENTS.md) §9.

- **Object-oriented for reuse (R29).** Model, metrics, and data handling are classes. `src/` exposes
  generic mechanisms; each version's *policy* is configuration in its thin `run_vN.py` - v2/v3 call
  the generic `Dataset.drop(*PROTECTED_ATTRIBUTES)` (the drop step v1 omits), and v3 adds the
  cost-sensitive flag. Never fork behaviour by copied code; if you duplicate logic across
  `run_vN.py`, push the mechanism into `src/` and keep the choice in the entry point.
- **Logging / traceability (R27).** Use the stdlib `logging` module - a module-level
  `logger = logging.getLogger(__name__)`, configurable level. Log the start of each pipeline step so
  a run can be traced. Never use bare `print` for tracing; reserve `print` for the final metrics
  report (SPECS §7.3).
- **Pipeline-step comments (R28).** Mark each stage with a numbered step comment so the pipeline
  reads top-to-bottom as its stages, e.g. `# Step 1 - load dataset`, `# Step 2 - build features`,
  `# Step 3 - train`, `# Step 4 - evaluate`.
- **Determinism (R30).** Fix `random_state` on every stochastic component. Never regenerate the
  committed dataset (SPECS §9.3) - treat the CSVs as fixed inputs.
- **Type hints + docstrings (R31).** Annotate every signature; docstring every module, class, and
  function.
- **Unit tests (R32).** pytest tests for `wheel.distance`, the three metrics, and dataset loading.

## Commands (SPECS §7)

```
pipenv install                  # create venv + install dependencies
pipenv sync                     # reproducible: install exactly the pinned versions
pipenv run python run_v1.py     # accurate baseline   → accuracy + macro-F1
pipenv run python run_v2.py     # fair                → + counterfactual flip-rate
pipenv run python run_v3.py     # gracefully failing  → + mean emotion distance
pipenv run pytest               # run the test suite
```

## Domain quick-reference

Plutchik order (positions 0–7):

```
0 joy · 1 trust · 2 fear · 3 surprise · 4 sadness · 5 disgust · 6 anger · 7 anticipation
d(a, b) = min(|i − j|, 8 − |i − j|)   ∈ {0..4}   # 0 same, 1 adjacent, 4 opposite
```

Splits under `data/` (all share the §2 schema):

| File | Role | Evaluates |
|---|---|---|
| `train.csv` | fit the model | - |
| `test.csv` | held-out | accuracy / macro-F1, emotion distance |
| `counterfactual.csv` | 27-cell identity grids, `text`+`emotion` fixed | flip-rate |

Per-version differences: **v1** keeps the protected attributes; **v2** drops them from the data
(text-only); **v3** drops them too + wheel-distance cost-sensitive training.

## Justifications (jPipe)

Executable **assurance cases** live under `justifications/` (see its README). They express, in the
[jPipe](https://www.jpipe.org) language, an *argument* for why a goal is reached - and the argument
runs.

- **Every justification is runnable; `deployable` is the complete one.** Each `.jd` compiles to its own
  `models/*.json` - 34 requirements, 7 goals, and the root
  `deployable = assemble(se_quality, fates, reproducible_science, utility, pedagogy, efficiency, rigor)` -
  so a single requirement or a whole goal executes on its own (`make run-r13`, `make run-g6_efficiency`).
  Work one requirement at a time and keep its model green; `make run` is the composed argument.
- **Where.** `justifications/` holds `deployable.jd` + the branch `.jd` at the top level, `requirements/`
  the shared requirement arguments, `steps/bindings/*.py` the executable evidence (loaded by the runner),
  `steps/lib/*.py` the helpers it imports (never loaded), `models/` and `diagrams/` the compiled output.
  The `.json`/`.svg` are committed; `model/` (what the run-produced facts read) stays git-ignored. Keep
  `lib/` outside the runner's glob: a module both imported and file-loaded becomes two module objects and
  declares its steps twice.
- **Facts are shared, checks are not.** Nine artifacts are cited by several requirements; no strategy
  label ever is. So `bindings/facts.py` holds *every* fact, one step per artifact, and `bindings/rNN.py`
  holds only that requirement's checks. A shared fact's step names **every citing requirement** among its
  ids (`@evidence("r16:e_entry", …, "r33:e_entry", …)`) - that is what keeps each model runnable alone,
  since `make run-r16` executes a model whose node is literally `r16:e_entry`. Ids that name no node in
  the model being run are left out. Binding is one to one: all of a step's ids must name the *same*
  node, so two artifacts that look alike but stay separate nodes (R23's and R24's generator, R14's and
  R24's per-version statistics) get a step each, sharing their code in `lib/repo.py`. Requirement arg
  files stay goal-agnostic and shared (`requirements/r13.jd`); the justification *name* inside a file is
  semantic (`fairness`).
- **Conclude at the goal level; argue evidence at the right altitude.** A goal justification
  (GOALS.md `Gnn`) `assemble`s the requirement arguments that serve it; never conclude at the
  requirement level. Inside a requirement `.jd`, keep the layers honest: **evidence leaves are plain
  facts / artifacts** ("the committed Pipfile.lock and its `[default]` resolved set", "the pipeline
  source files") that simply *exist* - no judgement; the **reasoning / check lives in a strategy**
  ("confront the lock's resolved distributions with the GPU/network denylist"); the **verdict is a
  sub-conclusion** ("the resolved environment offers no GPU or network capability"). A requirement is at minimum
  `conclusion + strategy + evidence`, but **decomposes into `fact → check (strategy) → verdict
  (sub-conclusion) → … → conclusion` whenever a would-be evidence leaf is really *a check applied to a
  fact*** - that is the tell it must be split (jPipe has a first-class `sub-conclusion` node;
  `X supports Y` wires the chain, and the runner sinks a conclusion when any leg fails). R9 is the
  exemplar: two `fact → check → verdict` legs (lock→denylist, source→import-scan) combined by a
  top strategy. Never write evidence like "a check confirms X" - that is a verdict wearing a fact's
  label.
- **Labels are terse - they are diagram nodes.** A label states its rung and stops: a leaf *names* the
  artifact, a strategy names what is confronted with what, a sub-conclusion states the verdict. Aim for
  one line, roughly a dozen words. Cut whatever does not change the pass/fail - contrapositive
  restatements ("with neither present, no runtime path exists, so execution stays CPU-only"),
  enumerations that belong in the backing (spelling out the whole GPU/network denylist), qualifiers the
  reader supplies anyway ("the *fitted* pipeline persisted under `model/`" → "the pipeline persisted
  under `model/`"). The rationale, the backing and the full lists go in the file's `/** */` header,
  which has no size limit; the nodes are read in a rendered SVG, which does. Terse labels also unify
  more readily across arguments (`assemble` matches on the label), which is the point - but see the
  renumbering hazard below.
- **Group with an intermediate when several requirements are one claim's failure modes.** Between a goal
  and a requirement there is room for a **reusable unit**: an `assemble` over the requirements that are
  the several ways *one* property can fail, named for that property and concluding at its own altitude.
  It is **not a GOALS.md goal** - it carries no `Gnn` tag, appears nowhere in the goal model, and is
  never a root - and it is not a requirement either, so it gets no `Rnn` tag and no file under
  `requirements/`. `well_formed = assemble(r3, r4, r5)` in `g3_reproducible_science.jd` is the exemplar:
  R3 (header), R4 (empty cell) and R5 (out-of-range value) are the three ways a committed record fails
  SPECS §2.2, and all three read the same committed splits, so G3.2 assembles one conformance claim
  beside its three relational ones instead of six flat sources. Use it when the grouped requirements
  share both a claim and their evidence; do **not** invent one merely to shorten an `assemble` list.
  **Where it lives follows its consumers:** host it in the branch file while one goal uses it (the
  goal-agnostic `requirements/` is for requirement arguments, and it is not one); the moment a second
  goal needs it, move it to its own top-level `.jd`, because a goal file must never be `load`ed by
  another goal. Say both facts in the host file's header - that it is an intermediate rather than a goal,
  and why these requirements group - since neither is visible in the rendered diagram.
- **Refine when an evidence leaf is another argument's conclusion.** When a requirement's evidence
  restates the conclusion of another requirement (flagged in the label with a trailing `(Rnn)`), use
  `refine(base, refiner) { hook: "<leaf_id>" }` instead of a bare leaf - it grafts the refiner's whole
  argument where that evidence was. jPipe forbids nested operators, so name the result
  (`justification justified_r20 is refine(r20, r22) { hook: "e_grid" }`) and `assemble` *that*. If the
  refiner is identical to a sub-tree already present, `assemble` **unifies** them into one shared
  `deployable:unified_*` node (the check runs once, supports both goals) - but note that inserting
  unified nodes **positionally renumbers** every later `unified_N`, cascading through the step
  bindings, so recompile and re-map ids deliberately. **Store every refine in its requirement file**
  (the uniform convention): split the body into `rNN_base`, `load` the refiner, and export
  `justification rNN is refine(rNN_base, refiner) { hook: "<leaf>" }` under the *reused* name, so every
  branch assembling `rNN` picks up the refined form untouched (no branch `.jd` change). Three exist -
  R20 <- R22, R1 <- R2, R19 <- R15. (jPipe also allows binding a refine at the branch under a new name
  like `justified_r20`, but we don't - keep it in the requirement file.)
- **Source every file (argument level).** Open each `.jd` with a `/** ... */` block comment tracing its
  argument to GOALS / REQUIREMENTS / DECISIONS. Keep the `.jd` at *what is claimed*; the concrete *how
  it is checked* belongs in the step code, not the `.jd`.
- **Evidence is real and executable.** The library targets **jpipe-runner 4** (`from jpipe_runner import
  …`). Bind each node with the decorator of its kind - `@evidence("<justification>:<local id>",
  observes={…}, produces=[…])` or `@strategy(…, consumes=[…])` - giving the name the `.jd` uses, never a
  positional `unified_N`; the runner resolves it against the node's id and every alias. (The three
  `refine` files declare `rNN_base`, so their ids read `r19_base:e_report`.) A step returns `Pass(…)`,
  carrying exactly the values it `produces`, or `Fail("why")` - never a bare boolean. An **evidence**
  step surfaces its *fact*: it **declares every file it reads in `observes`** (paths relative to the
  declaring file, so `../../../` is the repository root; the runner hashes them into the report and fails
  the evidence when one is missing) and produces the raw artifact (the parsed lock, the source text, the
  fitted step, the report a run printed). A fact that imports a module (the loader, the wheel, the
  fixtures) checks with `repo.imported_elsewhere` that it came from the file it observes (`Fail` with the reason it returns). The **strategy** it
  feeds `consumes` that datum and renders the *check*; it reads no file of its own. The discriminating
  logic sits in the strategy, never the leaf. Checks are **owned by the argument** - parse the Pipfile,
  AST-scan `src/`, read the report a run printed; never shell out to `pytest`, so the case stands on
  artifacts rather than on the test suite's verdicts. Restate the reference a check confronts an
  artifact with (the schema, a denylist, a metric's hand-derived expectation) in `steps/lib/`; importing
  it from `src/` would let a change to the code redefine what the code is held to. Each step's docstring
  opens with `[fact]` / `[check]`. Two env knobs select what is argued - `JPIPE_MODEL` (default `v2`) and
  `JPIPE_TIER` (default `rich`) - so pointing a run at `v1` exposes the accuracy-vs-fairness tension (v1
  clears Utility, fails Fairness).
- **Facts read run artifacts; they never train.** `make train` runs each `run_vN.py` at `JPIPE_TIER`
  and keeps `pipeline.joblib`, `metrics.json`, `predictions.json`, `report.txt` (stdout) and `trace.log` (stderr) under
  `model/<version>/`, retraining a version when the *content* of its entry point, `src/`, the tier's
  data or the lock changed, or the tier did (`.trained` records their digests), or when an artifact is
  missing or was rewritten by hand; the three versions train side by side. Every `run-*` depends on it. A fact observes those files and fails (`repo.unargued`) when `metrics.json` records
  another version or tier. No step writes a file another step observes: the two facts that need runs of
  their own (R25's CSV digests, R30's repeated runs) run the entry points at the smoke tier in child processes
  with `EMOTION_MODEL_DIR` pointed at a scratch folder (SPECS §10.1).
- **What the runner will reject.** Validation checks the library against the model before any step runs,
  and reports every problem at once: an evidence or strategy without a step (V04E), an id that names
  several nodes (V01E), a step whose ids name several nodes (V03E), an evidence that observes nothing
  (V07E) or produces nothing a step consumes (V10E), a consumed value no step *below the consumer*
  produces (V12E). A value is looked up among the consumer's own supporters, so two separate legs may
  produce the same name; a step above both that consumes it must say which with `Produced(…, by=…)`.
  Warnings (an unread input, an unconsumed output) do not fail a run, but `make validate` runs `--strict`
  and must stay clean. Per-requirement models still matter: a finished requirement validates and runs
  green long before the composed one can.
- **Sub-conclusions stay unbound; combining strategies are structural.** An unbound sub-conclusion
  defaults to PASS and SKIPs when a leg below it fails, which is the wanted behaviour. A strategy standing
  over sub-conclusions rather than evidence (a requirement's top `s`, and every `assemble`) carries no
  check of its own and its code is unreachable on failure, so `bindings/structural.py` binds them all in
  one loop over every compiled model in `models/`, each node once under the id it had in the model
  that created it (a step bound to `r29:s` also binds every composed node with `r29:s` among its
  origins, and the models composed inside a file, such as `maintainability`, are covered too). No variable names
  the model under way, so a run from the editor binds what `make run-<model>` binds.
- **Compile & run.** Everything goes through `justifications/Makefile` (the repo's only one, run from
  `justifications/`): `make models` / `make diagrams` compile, `make train` builds the run artifacts,
  `make run-<model>` runs one, `make run` runs the complete argument, `make validate` dry-runs the library
  against all 42 models with `--strict`, `make check` is the compile gate. `jpipe-runner` is a pipenv
  dev-package pinned at 4.6.0, run with `-p . --jobs auto` so the bindings can import `steps.lib` and
  independent steps run side by side; the compiler
  `jpipe` (4.x) is the brew/apt CLI and is always called `--headless`. Recompile the models after a
  compiler upgrade: the runner reads each element's `origins`, which only jPipe 4 writes. Adding a goal:
  inline it in (or add) a branch `.jd`, extend the `deployable` assemble, recompile, add its bindings,
  `make validate`.

## Guardrails

- The dataset is **frozen and committed** - don't regenerate it in the pipeline (SPECS §9.3).
- Keep the three `run_vN.py` entry points **thin**; all logic lives in `src/`.
- Don't reach for anything heavier than TF-IDF + Logistic Regression - CPU-only, no GPU, no network.
