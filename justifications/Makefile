# Renders the assurance case: every .jd to its .svg, plus the one executable model.
#
# The corpus has a shape, and these rules encode it:
#   - requirements/ are leaves. All but three load nothing, so an r-diagram depends
#     on its own file only. The three exceptions are the refine files (CLAUDE.md C02),
#     listed explicitly below and guarded by `make check-deps`.
#   - a g-branch assembles requirements, so it depends on all of them.
#   - deployable.jd assembles the branches, so it depends on everything.
#
# Model names are derived, never hard-coded:
#   requirements/rNN.jd -> model rNN          (the stem is the model)
#   gN_<model>.jd       -> model <model>      (the stem minus the leading gN_)
#
# `jpipe` is the compiler CLI (brew / apt), not the pipenv dev-package `jpipe-runner`.

JPIPE ?= jpipe

REQS     := $(wildcard requirements/*.jd)
BRANCHES := $(wildcard g[1-7]_*.jd)

REQ_SVG    := $(patsubst requirements/%.jd,diagrams/%.svg,$(REQS))
BRANCH_SVG := $(patsubst %.jd,diagrams/%.svg,$(BRANCHES))
ROOT_SVG   := diagrams/deployable.svg
MODEL_JSON := models/deployable.json

ALL_JD := deployable.jd $(BRANCHES) $(REQS)

.PHONY: all diagrams model check check-deps clean help require-jpipe
.DEFAULT_GOAL := help

all: diagrams model

diagrams: $(REQ_SVG) $(BRANCH_SVG) $(ROOT_SVG)

model: $(MODEL_JSON)

# --- rendering -------------------------------------------------------------

# A requirement: the stem is the model name.
diagrams/r%.svg: requirements/r%.jd | require-jpipe
	@mkdir -p $(@D)
	$(JPIPE) process -m r$* -i $< -f SVG -o $@

# A goal branch: the model is the stem with the leading gN_ removed.
# ${s#*_} is POSIX parameter expansion, so this is dash-safe in the devcontainer.
diagrams/g%.svg: g%.jd $(REQS) | require-jpipe
	@mkdir -p $(@D)
	@s='$*'; m="$${s#*_}"; \
	echo "$(JPIPE) process -m $$m -i $< -f SVG -o $@"; \
	$(JPIPE) process -m "$$m" -i $< -f SVG -o $@

$(ROOT_SVG): deployable.jd $(BRANCHES) $(REQS) | require-jpipe
	@mkdir -p $(@D)
	$(JPIPE) process -m deployable -i $< -f SVG -o $@

$(MODEL_JSON): deployable.jd $(BRANCHES) $(REQS) | require-jpipe
	@mkdir -p $(@D)
	$(JPIPE) process -m deployable -i $< -f json -o $@

# The only requirements that load another requirement: the three refine files.
# These lines add prerequisites to the pattern rule above. Keep in step with check-deps.
diagrams/r1.svg:  requirements/r2.jd
diagrams/r19.svg: requirements/r15.jd
diagrams/r20.svg: requirements/r22.jd

# --- checks ----------------------------------------------------------------

# The compile gate: a file passes only if the exit code is 0 AND stderr is empty.
# A failed load reports entirely on stderr and leaves stdout empty, so checking
# stdout alone would call a broken file clean.
check: | require-jpipe
	@fail=0; \
	for f in $(ALL_JD); do \
	  err=$$($(JPIPE) --headless diagnostic -i $$f 2>&1 >/dev/null); \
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
	rm -f $(REQ_SVG) $(BRANCH_SVG) $(ROOT_SVG) $(MODEL_JSON)

require-jpipe:
	@command -v $(JPIPE) >/dev/null 2>&1 || { \
	  echo "'$(JPIPE)' not found on PATH."; \
	  echo "  macOS:        brew install mcscert/tap/jpipe"; \
	  echo "  devcontainer: apt install jpipe"; \
	  echo "(the pipenv dev-package jpipe-runner executes models; this is the compiler)"; \
	  exit 1; }

help:
	@echo "make diagrams    render every .jd to diagrams/*.svg"
	@echo "make model       compile models/deployable.json (the one executable model)"
	@echo "make all         diagrams + model"
	@echo "make check       run the jpipe compile gate over every .jd"
	@echo "make check-deps  verify the hard-coded refine prerequisites still match"
	@echo "make clean       remove every generated .svg and .json"
