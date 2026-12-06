# Renders and runs the assurance case: every .jd to its .svg and its .json model.
#
# The corpus has a shape, and these rules encode it:
#   - requirements/ are leaves. All but three load nothing, so an r-target depends
#     on its own file only. The three exceptions are the refine files (CLAUDE.md C02),
#     listed explicitly below and guarded by `make check-deps`.
#   - a g-branch assembles requirements, so it depends on all of them.
#   - deployable.jd assembles the branches, so it depends on everything.
#
# Model names are derived, never hard-coded:
#   requirements/rNN.jd -> model rNN          (the stem is the model)
#   gN_<model>.jd       -> model <model>      (the stem minus the leading gN_)
#
# Every justification compiles to its own runnable model, so a requirement or a goal
# can be executed on its own (`make run-r13`, `make run-g6_efficiency`); `deployable`
# is the complete one. The step library is loaded whole for every run - a step whose
# ids name no node in the model being run is simply left out (jpipe-runner 4).
#
# The argument reads what a run produced - the pipeline, metrics.json, the report it
# prints and the trace it logs - but never trains. `make train` builds those artifacts
# under ../model/<version>/, and every `run-*` depends on it, so a change to the source,
# the data or the tier retrains before the argument is made.
#
# `jpipe` is the compiler CLI (brew / apt), not the pipenv dev-package `jpipe-runner`.
# It is always called --headless: the banner it prints otherwise goes to stdout and
# corrupts a piped or redirected .json.

JPIPE  ?= jpipe --headless
RUNNER ?= pipenv run jpipe-runner -p .
STEPS  ?= steps/bindings/*.py
PYTHON ?= pipenv run python

# What is argued: the version (v1, v2, v3) and the dataset tier (smoke, rich). Exported,
# so the step library (steps/lib/repo.py) and the training below agree on them.
JPIPE_MODEL ?= v2
JPIPE_TIER  ?= rich
export JPIPE_MODEL JPIPE_TIER
export PIPENV_VERBOSITY := -1

# The argument reads model/ where the training writes it, so a relocation exported in the
# shell (SPECS section 10.1) must reach neither.
unexport EMOTION_MODEL_DIR

REQS     := $(wildcard requirements/*.jd)
BRANCHES := $(wildcard g[1-7]_*.jd)

REQ_SVG    := $(patsubst requirements/%.jd,diagrams/%.svg,$(REQS))
BRANCH_SVG := $(patsubst %.jd,diagrams/%.svg,$(BRANCHES))
ROOT_SVG   := diagrams/deployable.svg

REQ_JSON    := $(patsubst requirements/%.jd,models/%.json,$(REQS))
BRANCH_JSON := $(patsubst %.jd,models/%.json,$(BRANCHES))
ROOT_JSON   := models/deployable.json
ALL_JSON    := $(REQ_JSON) $(BRANCH_JSON) $(ROOT_JSON)

ALL_JD := deployable.jd $(BRANCHES) $(REQS)

VERSIONS   := v1 v2 v3
MODEL_DIR  := ../model
PIPELINE   := $(wildcard ../src/*.py)
TIER_DATA  := $(wildcard ../data/$(JPIPE_TIER)/*.csv)
TIER_STAMP := $(MODEL_DIR)/.tier
TRAINED    := $(VERSIONS:%=$(MODEL_DIR)/%/.trained)

.PHONY: all diagrams models train run validate check check-deps clean help require-jpipe FORCE
.DEFAULT_GOAL := help

all: diagrams models

diagrams: $(REQ_SVG) $(BRANCH_SVG) $(ROOT_SVG)

models: $(ALL_JSON)

# --- rendering -------------------------------------------------------------

# A requirement: the stem is the model name.
diagrams/r%.svg: requirements/r%.jd | require-jpipe
	@mkdir -p $(@D)
	$(JPIPE) process -m r$* -i $< -f SVG -o $@

models/r%.json: requirements/r%.jd | require-jpipe
	@mkdir -p $(@D)
	$(JPIPE) process -m r$* -i $< -f json -o $@

# A goal branch: the model is the stem with the leading gN_ removed.
# ${s#*_} is POSIX parameter expansion, so this is dash-safe in the devcontainer.
diagrams/g%.svg: g%.jd $(REQS) | require-jpipe
	@mkdir -p $(@D)
	@s='$*'; m="$${s#*_}"; \
	echo "$(JPIPE) process -m $$m -i $< -f SVG -o $@"; \
	$(JPIPE) process -m "$$m" -i $< -f SVG -o $@

models/g%.json: g%.jd $(REQS) | require-jpipe
	@mkdir -p $(@D)
	@s='$*'; m="$${s#*_}"; \
	echo "$(JPIPE) process -m $$m -i $< -f json -o $@"; \
	$(JPIPE) process -m "$$m" -i $< -f json -o $@

$(ROOT_SVG): deployable.jd $(BRANCHES) $(REQS) | require-jpipe
	@mkdir -p $(@D)
	$(JPIPE) process -m deployable -i $< -f SVG -o $@

$(ROOT_JSON): deployable.jd $(BRANCHES) $(REQS) | require-jpipe
	@mkdir -p $(@D)
	$(JPIPE) process -m deployable -i $< -f json -o $@

# The only requirements that load another requirement: the three refine files.
# These lines add prerequisites to the pattern rules above. Keep in step with check-deps.
diagrams/r1.svg:  requirements/r2.jd
diagrams/r19.svg: requirements/r15.jd
diagrams/r20.svg: requirements/r22.jd
models/r1.json:   requirements/r2.jd
models/r19.json:  requirements/r15.jd
models/r20.json:  requirements/r22.jd

# --- training --------------------------------------------------------------

# What a run of each version leaves under ../model/<version>/: pipeline.joblib,
# metrics.json and predictions.json (written by run_vN.py itself), report.txt (what it
# prints) and trace.log (what it logs). The facts read all five. A version is retrained when its entry point,
# the source, the tier's data, the lock or the tier changed; `.trained` marks a run that
# finished, so a run that failed is attempted again next time. The run's own artifacts are
# prerequisites too: a run of run_vN.py by hand rewrites them, and the next `make train`
# trains again at JPIPE_TIER rather than leave the argument a model of another tier. One that
# is missing forces a run, since a wildcard would otherwise just drop it from the list.
train: $(TRAINED)

RUN_ARTIFACTS := pipeline.joblib metrics.json predictions.json report.txt trace.log
# $(call run_artifacts,v2): the artifacts of v2's run that exist, plus FORCE if one is missing.
present_artifacts = $(wildcard $(addprefix $(MODEL_DIR)/$(1)/,$(RUN_ARTIFACTS)))
run_artifacts = $(call present_artifacts,$(1)) \
  $(if $(filter $(words $(RUN_ARTIFACTS)),$(words $(call present_artifacts,$(1)))),,FORCE)

# Rewritten only when the tier changes, so a switch of tier retrains, and nothing else does.
$(TIER_STAMP): FORCE
	@mkdir -p $(@D)
	@[ "$$(cat $@ 2>/dev/null)" = "$(JPIPE_TIER)" ] || echo "$(JPIPE_TIER)" > $@

.SECONDEXPANSION:
$(MODEL_DIR)/%/.trained: ../run_%.py $(PIPELINE) $(TIER_DATA) ../Pipfile.lock $(TIER_STAMP) \
                         $$(call run_artifacts,$$*)
	@mkdir -p $(@D)
	@echo "train $* at the $(JPIPE_TIER) tier"
	@cd .. && $(PYTHON) run_$*.py --tier $(JPIPE_TIER) \
	  > model/$*/report.txt 2> model/$*/trace.log || { cat model/$*/trace.log; exit 1; }
	@touch $@

# --- running ---------------------------------------------------------------

# Execute one model against the step library: `make run-r13`, `make run-g2_fates`,
# `make run-deployable`. JPIPE_TARGET tells the library which model is under way, so
# steps/bindings/structural.py can bind that model's own assemble strategies.
run-%: models/%.json train
	JPIPE_TARGET=$< $(RUNNER) -l '$(STEPS)' $<

# The complete argument.
run: run-deployable

# Validate the step library against every model, calling no step: each evidence and
# strategy has exactly one step, every id resolves, and every value a step consumes is
# produced below it. --strict, so a warning fails too. A shared fact missing one of its
# citing requirements shows up here, as an unbound evidence in that requirement's model.
validate: $(ALL_JSON)
	@fail=0; \
	for m in $(ALL_JSON); do \
	  if JPIPE_TARGET=$$m $(RUNNER) --dry-run --strict -l '$(STEPS)' $$m >/dev/null 2>&1; then \
	    echo "ok    $$m"; \
	  else \
	    echo "FAIL  $$m"; JPIPE_TARGET=$$m $(RUNNER) --dry-run --strict -l '$(STEPS)' $$m; fail=1; \
	  fi; \
	done; \
	exit $$fail

# --- checks ----------------------------------------------------------------

# The compile gate: a file passes only if the exit code is 0 AND stderr is empty.
# A failed load reports entirely on stderr and leaves stdout empty, so checking
# stdout alone would call a broken file clean.
check: | require-jpipe
	@fail=0; \
	for f in $(ALL_JD); do \
	  err=$$($(JPIPE) diagnostic -i $$f 2>&1 >/dev/null); \
	  if [ $$? -ne 0 ] || [ -n "$$err" ]; then \
	    echo "FAIL  $$f"; echo "$$err"; fail=1; \
	  else \
	    echo "ok    $$f"; \
	  fi; \
	done; \
	exit $$fail

# Fails if a requirement gained a `load` that the hard-coded prerequisites miss,
# turning a silently stale Makefile into a build error.
check-deps:
	@found=$$(grep -l '^load' $(REQS) | sed 's|requirements/||; s|\.jd$$||' | sort | tr '\n' ' '); \
	expected="r1 r19 r20 "; \
	if [ "$$found" != "$$expected" ]; then \
	  echo "check-deps: requirements with a 'load' have changed."; \
	  echo "  found:      [$$found]"; \
	  echo "  hard-coded: [$$expected]"; \
	  echo "  -> update the refine prerequisites in the Makefile."; \
	  exit 1; \
	fi; \
	echo "ok    refine prerequisites match the corpus"

# --- housekeeping ----------------------------------------------------------

clean:
	rm -f $(REQ_SVG) $(BRANCH_SVG) $(ROOT_SVG) $(ALL_JSON)

require-jpipe:
	@command -v $(firstword $(JPIPE)) >/dev/null 2>&1 || { \
	  echo "'$(firstword $(JPIPE))' not found on PATH."; \
	  echo "  macOS:        brew install mcscert/tap/jpipe"; \
	  echo "  devcontainer: apt install jpipe"; \
	  echo "(the pipenv dev-package jpipe-runner executes models; this is the compiler)"; \
	  exit 1; }

FORCE:

help:
	@echo "make diagrams    render every .jd to diagrams/*.svg"
	@echo "make models      compile every .jd to its own runnable models/*.json"
	@echo "make all         diagrams + models"
	@echo "make run-<model> run one model (run-r13, run-g6_efficiency, run-deployable)"
	@echo "make run         run the complete argument (= run-deployable)"
	@echo "make train       train every version at JPIPE_TIER, if the source, data or tier changed"
	@echo "make validate    dry-run the step library against every model (--strict)"
	@echo "make check       run the jpipe compile gate over every .jd"
	@echo "make check-deps  verify the hard-coded refine prerequisites still match"
	@echo "make clean       remove every generated .svg and .json"
