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
# is the complete one. The step library is loaded whole for every run - a @jpipe_link
# id that names no node in the model being run is simply ignored.
#
# `jpipe` is the compiler CLI (brew / apt), not the pipenv dev-package `jpipe-runner`.
# It is always called --headless: the banner it prints otherwise goes to stdout and
# corrupts a piped or redirected .json.

JPIPE  ?= jpipe --headless
RUNNER ?= pipenv run jpipe-runner
STEPS  ?= steps/bindings/*.py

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

.PHONY: all diagrams models run audit audit-strict check check-deps clean help require-jpipe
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

# --- running ---------------------------------------------------------------

# Execute one model against the step library: `make run-r13`, `make run-g2_fates`,
# `make run-deployable`. JPIPE_TARGET tells the library which model is under way, so
# steps/bindings/structural.py can bind that model's own assemble strategies.
run-%: models/%.json
	JPIPE_TARGET=$< $(RUNNER) -l '$(STEPS)' $<

# The complete argument.
run: run-deployable

# Which nodes have no binding, which keys resolve ambiguously, and which requirement
# citing a shared fact is missing from that fact's @jpipe_link stack. Fails on an error;
# `make audit-strict` also fails on a node that is merely not bound yet - the gate for a
# finished corpus, too noisy while the library is still being written.
audit: $(ALL_JSON)
	pipenv run python steps/lib/audit.py

audit-strict: $(ALL_JSON)
	pipenv run python steps/lib/audit.py --strict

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

help:
	@echo "make diagrams    render every .jd to diagrams/*.svg"
	@echo "make models      compile every .jd to its own runnable models/*.json"
	@echo "make all         diagrams + models"
	@echo "make run-<model> run one model (run-r13, run-g6_efficiency, run-deployable)"
	@echo "make run         run the complete argument (= run-deployable)"
	@echo "make audit       report unbound nodes and unresolved binding keys"
	@echo "make audit-strict  audit, failing while any node is still unbound"
	@echo "make check       run the jpipe compile gate over every .jd"
	@echo "make check-deps  verify the hard-coded refine prerequisites still match"
	@echo "make clean       remove every generated .svg and .json"
