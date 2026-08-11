"""The facts: one function per artifact the assurance case reads.

An evidence leaf names an artifact that simply *exists* - "The committed Pipfile.lock", "The
pipeline source under src/". It surfaces that artifact and passes it on; it renders no
judgement. The judgement is a strategy's, in the per-requirement modules beside this one.

**Why every fact lives here.** Eight artifacts are cited by more than one requirement - the
entry points by seven of them - and jPipe unifies them into a single node in a composed model,
which may be bound exactly once. No strategy is ever shared. So the corpus splits along that
seam: facts are a shared vocabulary, checks belong to their requirement. It is also how the
runner sees the world - its context is one flat namespace with one producer per variable.

**Why the stacked links.** A shared artifact carries one ``@jpipe_link`` per citing requirement,
naming each in the language of its own ``.jd``. That is what makes the models independently
runnable: ``make run-r16`` executes a model whose node is literally ``r16:e_entry``, so a fact
carrying only one of the seven keys would leave the other six requirements unrunnable. In a
composed model the keys collapse onto the unified node - one matches, the rest name no node and
are ignored.

A fact returns ``False`` when its artifact is absent. That is the honest verdict: an argument
about a model cannot be made where no model exists, and the runner sinks the whole leg.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo

# --- the environment -----------------------------------------------------------------


@jpipe_link("r9:e_pipfile")
@jpipe_link("r10:e_lock")
@jpipe_link("r11:e_lock")
@jpipe(produce=["locked_distributions"])
def fact_locked_distributions(produce) -> bool:
    """[fact] The committed Pipfile.lock - every distribution it resolves, transitive included."""
    distributions = repo.locked_distributions()
    produce("locked_distributions", distributions)
    return bool(distributions)


# --- the source ----------------------------------------------------------------------


@jpipe_link("r9:e_source")
@jpipe(produce=["pipeline_imports"])
def fact_pipeline_imports(produce) -> bool:
    """[fact] The committed pipeline source - the modules src/ and the entry points import."""
    imports = repo.pipeline_imports()
    produce("pipeline_imports", imports)
    return bool(imports)


# --- the trained model ---------------------------------------------------------------


@jpipe_link("r7:e_step")
@jpipe(produce=["text_feature_step"])
def fact_text_feature_step(produce) -> bool:
    """[fact] The fitted text-feature step of the pipeline under model/."""
    try:
        step = repo.text_feature_step()
    except (FileNotFoundError, KeyError, StopIteration):
        return False
    produce("text_feature_step", step)
    return True


@jpipe_link("r8:e_pipeline")
@jpipe(produce=["classifier_step"])
def fact_classifier_step(produce) -> bool:
    """[fact] The pipeline persisted under model/ and its classifier step."""
    try:
        step = repo.classifier_step()
    except (FileNotFoundError, KeyError):
        return False
    produce("classifier_step", step)
    return True
