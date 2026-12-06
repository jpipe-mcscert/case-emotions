# Renders and runs the assurance case: every .jd to its .svg and its .json model.
#
# The corpus has a shape, and these rules encode it:
#   - requirements/ are leaves. All but three load nothing, so an r-target depends
#     on its own file only. The three exceptions are the refine files (CLAUDE.md C02),
#     whose extra prerequisites are read from their own `load` lines.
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
# --jobs auto: steps the argument does not order run side by side, one thread per CPU. The step
# library is safe for it (steps/lib/repo.py: no global patching, one import lock).
RUNNER ?= pipenv run jpipe-runner -p . --jobs auto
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
TRAINED    := $(VERSIONS:%=$(MODEL_DIR)/%/.trained)

.PHONY: all diagrams models train run validate check clean help require-jpipe FORCE
.DEFAULT_GOAL := help

all: diagrams models

diagrams: $(REQ_SVG) $(BRANCH_SVG) $(ROOT_SVG)

models: $(ALL_JSON)

# --- rendering -------------------------------------------------------------

# A .jd compiles to two files at once, its diagram and its runnable model, so each rule below
# has both as targets: make runs the recipe once for the pair.
# $(call compile,<.jd file>,<model name>,<output stem>); the model name may be a shell expression.
define compile
@mkdir -p diagrams models
$(JPIPE) process -m $(2) -i $(1) -f SVG -o diagrams/$(3).svg
$(JPIPE) process -m $(2) -i $(1) -f json -o models/$(3).json
endef

# A requirement: the stem is the model name.
diagrams/r%.svg models/r%.json: requirements/r%.jd | require-jpipe
	$(call compile,$<,r$*,r$*)

# A goal branch: the model is the stem with the leading gN_ removed (the stem of
# g3_reproducible_science is 3_reproducible_science; dropping "3_" leaves the model).
branch_model = $(patsubst $(firstword $(subst _, ,$(1)))_%,%,$(1))
diagrams/g%.svg models/g%.json: g%.jd $(REQS) | require-jpipe
	$(call compile,$<,$(call branch_model,$*),g$*)

# The root, deployable.jd: the stem is the model name. A pattern rule, because only a pattern
# rule groups its two targets on GNU make 3.81 (macOS); defined after the branch rule, so a
# gN_ file still matches that one (3.81 takes the first rule that applies, later makes the
# shortest stem).
diagrams/%.svg models/%.json: %.jd $(BRANCHES) $(REQS) | require-jpipe
	$(call compile,$<,$*,$*)

# The requirements that load another - the refine files - need the loaded file as well. The
# pairs are read from the `load` lines themselves, so a new refine needs no edit here.
REQ_LOADS := $(shell grep -H '^load' $(REQS) | sed -E 's|^requirements/([^.]+)[.]jd:load "([^"]+)[.]jd".*|\1:\2|')
$(foreach pair,$(REQ_LOADS),$(eval \
  diagrams/$(word 1,$(subst :, ,$(pair))).svg models/$(word 1,$(subst :, ,$(pair))).json: \
  requirements/$(word 2,$(subst :, ,$(pair))).jd))

# --- training --------------------------------------------------------------

# What a run of each version leaves under ../model/<version>/: pipeline.joblib,
# metrics.json and predictions.json (written by run_vN.py itself), report.txt (what it
# prints) and trace.log (what it logs). The facts read all five.
#
# A version is retrained when the *content* of its inputs changed - its entry point, the
# source, the tier's data, the lock - or the tier did, so a checkout that merely touches a file
# retrains nothing. `.trained` records the digests of the inputs its run was made from, written
# once the run finished: a run that failed leaves the old record, and is attempted again next
# time. A version is also retrained when one of its artifacts is missing, or newer than the
# record - a run of run_vN.py by hand rewrites them, and the argument must not be left a model
# of another tier. The decision is taken in the recipe, by comparing contents, rather than by
# make's timestamps: GNU make 3.81 (macOS) compares them to the second, and a change made in
# the second a training finished would go unseen.
#
# The versions train side by side: each fits at most five cross-validation folds at a time,
# so three of them share a multi-core machine well (about 12 s for all three at the rich tier
# on an 18-core laptop, against about 40 s one after the other).
train:
	@$(MAKE) --no-print-directory -j$(words $(VERSIONS)) $(TRAINED)

RUN_ARTIFACTS := pipeline.joblib metrics.json predictions.json report.txt trace.log

# sha256sum (Linux, the devcontainer) or shasum (macOS), whichever the machine has.
SHA256 := $(shell command -v sha256sum >/dev/null 2>&1 && echo sha256sum || echo shasum -a 256)

$(MODEL_DIR)/%/.trained: FORCE
	@mkdir -p $(@D)
	@inputs="$$(echo "tier $(JPIPE_TIER)"; $(SHA256) ../run_$*.py $(PIPELINE) $(TIER_DATA) ../Pipfile.lock)"; \
	current=yes; \
	[ "$$inputs" = "$$(cat $@ 2>/dev/null)" ] || current=no; \
	for artifact in $(RUN_ARTIFACTS); do \
	  [ -f $(@D)/$$artifact ] || current=no; \
	done; \
	[ -z "$$(find $(@D) -maxdepth 1 -type f -newer $@ 2>/dev/null)" ] || current=no; \
	[ "$$current" = yes ] && exit 0; \
	echo "train $* at the $(JPIPE_TIER) tier"; \
	( cd .. && $(PYTHON) run_$*.py --tier $(JPIPE_TIER) > model/$*/report.txt 2> model/$*/trace.log ) \
	  || { cat $(@D)/trace.log; exit 1; }; \
	printf '%s\n' "$$inputs" > $@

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
	@echo "make clean       remove every generated .svg and .json"
