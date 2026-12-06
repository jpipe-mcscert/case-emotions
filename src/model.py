"""The emotion classifier: TF-IDF + multinomial Logistic Regression (SPECS section 3, section 5).

One class, :class:`EmotionClassifier`, wraps a scikit-learn :class:`~sklearn.pipeline.Pipeline`
that chains the feature transformer (:func:`src.data.build_feature_transformer`) with a linear
classifier. The tutorial versions differ only by two flags configured in their thin entry points:
the classifier reacts to the columns its training split exposes (a fair version drops the protected
attributes, so its model becomes text-only; the naive baseline keeps them and gets text + one-hot),
and the ``cost_sensitive`` flag switches on v3's wheel-distance-aware training (SPECS section 5.3). The
model never references the "protected" concept - the fairness decision lives in the entry point, not
here (R29).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import Pipeline

from . import RANDOM_STATE, TEXT_COLUMN
from .data import Dataset, build_feature_transformer
from .wheel import cost_matrix_for

logger = logging.getLogger(__name__)

#: Iteration cap for the L-BFGS solver - TF-IDF feature spaces need more than the default 100 to
#: converge on this task.
_MAX_ITER: int = 2000

#: Inverse-regularization candidates searched by cross-validation. The scikit-learn default C=1.0
#: over-regularizes the mixed feature space: the dense one-hot protected-attribute columns (value
#: 1.0) swamp the many tiny TF-IDF weights under the shared L2 penalty, so the model underfits the
#: text and the naive baseline fails to exploit those columns. Cross-validating C over this grid
#: (same grid for every version) lets each pipeline pick an appropriate penalty.
C_GRID: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

#: Stratified folds for the C search. Deterministic: StratifiedKFold does not shuffle by default,
#: so selection is reproducible (R30).
CV_FOLDS: int = 5

#: Worker processes for the cross-validation folds (``-1``: one per CPU core). The folds are fitted
#: independently and gathered in a fixed order, so the selected ``C``, the calibration and every
#: prediction are the same whatever the count (R30); only the wall-clock time changes. Only the
#: outermost cross-validation runs in parallel: the ``C`` search, or for v3 the calibration folds,
#: each of which then searches ``C`` on its own - nesting both would start a thread per core inside
#: every fold's process and oversubscribe the CPU.
N_JOBS: int = -1

#: Exponent applied to wheel distance when pricing v3's cost-minimizing decision
#: (:func:`src.wheel.cost_matrix_for`). ``1.0`` is the raw wheel distance {0..4}; ``> 1`` makes the
#: cost **convex**, so opposite-emotion mistakes are penalized super-linearly and the decision trades
#: near-misses to avoid opposites (SPECS section 5.3). This prices the *decision* only - evaluation always
#: scores raw wheel distance (:func:`src.metrics.emotion_distance`). ``1.5`` was chosen empirically on
#: the rich tier as v3's operating point on the graceful-failure/accuracy frontier: it cuts the
#: severe-error rate ~ 38% versus v2 (its headline gain) while accepting lower accuracy and higher
#: mean distance - the deliberate cost of failing gracefully (the raw-distance rule is already
#: mean-distance-optimal, so the severe-error tail can only shrink by trading these off).
COST_POWER: float = 1.5

#: Probability-calibration method for v3's decision model, or ``None`` to skip calibration. When set
#: (``"sigmoid"``/``"isotonic"``), the base LogisticRegression is wrapped in
#: :class:`~sklearn.calibration.CalibratedClassifierCV` before the cost-minimizing decision, so the
#: Bayes ``argmin`` acts on calibrated posteriors and the convex cost bites where it should (SPECS
#: section 5.3). ``"sigmoid"`` (Platt) chosen empirically on the rich tier.
CALIBRATION_METHOD: str | None = "sigmoid"


class EmotionClassifier:
    """A single-label emotion classifier over TF-IDF (+ one-hot) features (R7/R8).

    Composes a feature transformer with a multinomial Logistic Regression into one scikit-learn
    pipeline, built at :meth:`train` time from the feature columns present in the training split, so
    fitting the vocabulary and the classifier happens together on training data only. The
    regularization strength ``C`` is chosen by cross-validation over :data:`C_GRID`
    (:class:`~sklearn.linear_model.LogisticRegressionCV`), using the *same* grid and folds for every
    version so v1/v2/v3 stay comparable. Determinism is fixed via ``random_state`` and unshuffled
    stratified folds (R30).

    When ``cost_sensitive`` is set (v3, SPECS section 5.3), the model becomes wheel-distance-aware so it
    prefers near-miss mistakes over opposite-emotion ones (R14): its posteriors are **calibrated**
    (:data:`CALIBRATION_METHOD`) and it then decides by the **cost-minimizing Bayes rule** - wrapped
    in a :class:`CostMinimizingClassifier` (so the behaviour persists with the fitted pipeline), it
    outputs ``argmin`` expected *convex* wheel-distance (:data:`COST_POWER`) rather than ``argmax``
    probability. Because the raw-distance rule is already mean-distance-optimal, the convex cost buys a
    lower **severe-error rate** (v3's headline) only by accepting lower accuracy and higher mean
    distance - the deliberate price of failing gracefully.
    """

    def __init__(self, random_state: int = RANDOM_STATE, cost_sensitive: bool = False) -> None:
        """Configure the classifier.

        The pipeline is built later, in :meth:`train`, once the training columns are known.

        Args:
            random_state: Seed for the classifier, fixed for reproducibility (R30).
            cost_sensitive: When ``True``, make the model wheel-distance-aware - calibrate its
                posteriors and decide by the convex cost-minimizing Bayes rule (v3, SPECS section 5.3, R14).
                When ``False`` (v1/v2), decide by ``argmax`` probability as usual.
        """
        self.random_state = random_state
        self.cost_sensitive = cost_sensitive
        self.pipeline: Pipeline | None = None

    def _build_pipeline(self, categorical_columns: list[str]) -> Pipeline:
        """Compose the feature transformer (for the given categorical columns) with the classifier.

        When :attr:`cost_sensitive` is set (v3, SPECS section 5.3), the base classifier is wrapped in
        :class:`~sklearn.calibration.CalibratedClassifierCV` (if :data:`CALIBRATION_METHOD` is set)
        so its posteriors are calibrated, then in :class:`CostMinimizingClassifier` so ``predict``
        returns the least-expected-cost emotion under the convex :data:`COST_POWER` cost.

        Args:
            categorical_columns: Protected-attribute columns to one-hot-encode (empty => text only).
        """
        # LogisticRegressionCV cross-validates C over C_GRID and refits on the full training split;
        # it is multinomial for multiclass targets under the default L-BFGS solver (R8). l1_ratios
        # (elasticnet-only; our penalty is l2) and use_legacy_attributes are pinned to their future
        # scikit-learn 1.10 defaults to silence FutureWarnings - both are inert on the fit.
        calibrated = self.cost_sensitive and CALIBRATION_METHOD is not None
        classifier: BaseEstimator = LogisticRegressionCV(
            Cs=list(C_GRID), cv=CV_FOLDS, scoring="accuracy",
            max_iter=_MAX_ITER, random_state=self.random_state,
            n_jobs=None if calibrated else N_JOBS,
            l1_ratios=(0,), use_legacy_attributes=False,
        )
        # v3's decision model: calibrate the posteriors (so the Bayes argmin is well-founded), then
        # wrap in the cost-minimizing decision. Both stay inside the pipeline, so a persisted model
        # keeps calibrating and deciding by minimum cost with no extra wiring (SPECS section 10).
        if calibrated:
            classifier = CalibratedClassifierCV(classifier, method=CALIBRATION_METHOD, cv=CV_FOLDS,
                                                n_jobs=N_JOBS)
        if self.cost_sensitive:
            classifier = CostMinimizingClassifier(classifier, cost_power=COST_POWER)
        return Pipeline(
            steps=[
                ("features", build_feature_transformer(categorical_columns)),
                ("classifier", classifier),
            ]
        )

    @classmethod
    def from_pipeline(cls, pipeline: Pipeline) -> "EmotionClassifier":
        """Wrap an already-fitted pipeline (e.g. one loaded from disk) as a classifier (SPECS section 10.2).

        Used by the classify facade: :class:`~src.persistence.ModelStore` returns the bare fitted
        pipeline, and this rebinds it onto an :class:`EmotionClassifier` so :meth:`classify` and
        :meth:`predict` are available without retraining. The pipeline already encodes which columns
        it uses, so no feature configuration is needed here.

        Args:
            pipeline: A fitted scikit-learn pipeline (feature transformer + classifier).

        Returns:
            An :class:`EmotionClassifier` whose :attr:`pipeline` is the given fitted one.
        """
        instance = cls()
        instance.pipeline = pipeline
        return instance

    def train(self, dataset: Dataset) -> "EmotionClassifier":
        """Fit the pipeline on a training split, selecting ``C`` by cross-validation (SPECS section 8.1).

        Builds the feature transformer from the columns the split exposes: ``text`` is always
        TF-IDF-vectorized, and every *other* present feature column (i.e. the protected attributes
        that were not dropped) is one-hot-encoded. A split whose protected columns were dropped
        therefore yields a text-only model. When :attr:`cost_sensitive` is set, the fitted pipeline
        calibrates its posteriors and decides by the convex cost-minimizing rule (SPECS section 5.3, R14);
        the labels themselves are never altered.

        Args:
            dataset: The ``train`` split to fit on.

        Returns:
            ``self``, fitted, to allow chaining.
        """
        categorical_columns = [col for col in dataset.X.columns if col != TEXT_COLUMN]
        logger.info("Training classifier on %d rows (categorical_columns=%s, cost_sensitive=%s)",
                    len(dataset), categorical_columns, self.cost_sensitive)
        # v3's final model calibrates its posteriors and decides by minimum convex cost (the
        # CostMinimizingClassifier wrapper); v1/v2 decide by argmax. Either way the fit is on the true
        # labels - cost-sensitivity lives entirely in the (persisted) decision, not the targets.
        self.pipeline = self._build_pipeline(categorical_columns)
        self.pipeline.fit(dataset.X, dataset.y)
        # Trace the cross-validated choice (R27). C_ holds the selected C, one value under the
        # multinomial fit. v1/v2 run one search; v3 runs one inside each calibration fold, so it
        # selects one C per fold.
        searches = list(_fitted_searches(self.pipeline.named_steps["classifier"]))
        selected = ", ".join(f"{float(np.unique(search.C_)[0]):g}" for search in searches)
        if len(searches) == 1:
            logger.info("Selected C=%s by %d-fold CV", selected, CV_FOLDS)
        elif searches:
            logger.info("Selected C=%s by %d-fold CV, one per calibration fold", selected, CV_FOLDS)
        # Drop what only the C search needed: each fitted LogisticRegressionCV keeps the coefficients
        # of every fold at every C (coefs_paths_), about 35 times its final coef_. Prediction reads
        # coef_ and intercept_ alone, so the model behaves the same and persists far smaller.
        for search in searches:
            del search.coefs_paths_
        return self

    def predict(self, dataset: Dataset) -> np.ndarray:
        """Predict one emotion label per row of ``dataset`` (R1).

        The model reads the columns it was fitted on (``feature_names_in_``) and nothing else, so a
        split can carry more columns than the model uses: a text-only model (v2/v3) fed a split that
        still holds the protected attributes ignores them. A column the model was fitted on must be
        present, though - a split stripped of what the model needs is an error, not a guess.

        Args:
            dataset: The split to classify (e.g. ``test`` or ``counterfactual``).

        Returns:
            A 1-D array of predicted emotion labels, aligned with ``dataset``'s rows.

        Raises:
            KeyError: If ``dataset`` lacks a column the model was fitted on.
        """
        assert self.pipeline is not None, "call train() or from_pipeline() before predict()"
        logger.info("Predicting on %d rows", len(dataset))
        return self.pipeline.predict(dataset.X[list(self.pipeline.feature_names_in_)])

    def classify(self, text: str) -> str:
        """Classify a single free-text message into one emotion label (SPECS section 10.2, R35).

        Version-agnostic: it feeds only the message and lets the fitted pipeline use whatever columns
        it was trained on. It reads those columns from the transformer (``feature_names_in_``), puts
        ``text`` in the text column, and leaves any other column blank. A text-only model (v2/v3)
        needs nothing more; the naive baseline's protected-attribute columns receive an unknown
        (blank) value, which its ``OneHotEncoder(handle_unknown="ignore")`` turns into an all-zero
        block - so the prediction is driven by the text either way, with no protected input required.

        Args:
            text: The message to classify.

        Returns:
            The single predicted emotion label.
        """
        assert self.pipeline is not None, "call train() or from_pipeline() before classify()"
        logger.info("Classifying one message")
        columns = list(self.pipeline.named_steps["features"].feature_names_in_)
        record = pd.DataFrame(
            [{col: (text if col == TEXT_COLUMN else "") for col in columns}],
            columns=columns,
        )
        return str(self.pipeline.predict(record)[0])


def _fitted_searches(estimator: object) -> Iterator[LogisticRegressionCV]:
    """Yield every fitted :class:`~sklearn.linear_model.LogisticRegressionCV` inside ``estimator``.

    Follows the wrappers :meth:`EmotionClassifier._build_pipeline` may add: the cost-minimizing
    decision's fitted ``estimator_``, and each fold model of the calibration wrapper.

    Args:
        estimator: The pipeline's fitted classifier step.

    Yields:
        Each fitted search, in fold order.
    """
    if isinstance(estimator, LogisticRegressionCV):
        yield estimator
        return
    inner = getattr(estimator, "estimator_", None)
    if inner is not None:
        yield from _fitted_searches(inner)
    for calibrated in getattr(estimator, "calibrated_classifiers_", []):
        yield from _fitted_searches(calibrated.estimator)


class CostMinimizingClassifier(BaseEstimator, ClassifierMixin):
    """Wrap a probabilistic classifier so ``predict`` returns the least-cost emotion (section 5.3, R14).

    A scikit-learn meta-estimator: it fits a wrapped classifier normally, but its ``predict`` outputs
    the Bayes cost-minimizing label - ``argmin_i Sum_j P(j|x)*distance(i, j)`` over the wheel cost
    matrix (:func:`_min_cost_labels`) - instead of the most probable one, so mistakes fall on
    near-miss emotions. Being an estimator, it serializes *inside* the fitted pipeline, so a loaded
    model (the classify facade) keeps making cost-minimizing decisions with no extra wiring (section 10).
    Probabilities are passed through unchanged via :meth:`predict_proba`.
    """

    def __init__(self, estimator: BaseEstimator, cost_power: float = COST_POWER) -> None:
        """Store the classifier to wrap (must expose ``predict_proba`` and ``classes_``).

        Args:
            estimator: The base probabilistic classifier whose decisions are made cost-sensitive.
            cost_power: Exponent for the wheel-distance cost matrix (:func:`src.wheel.cost_matrix_for`);
                ``> 1`` makes the decision favour near-miss over opposite errors. Stored as a plain
                param so it serializes with the fitted model and survives ``clone`` (SPECS section 5.3, section 10).
        """
        self.estimator = estimator
        self.cost_power = cost_power

    def fit(self, X: object, y: object) -> "CostMinimizingClassifier":
        """Fit a fresh clone of the wrapped classifier and record its class order.

        Args:
            X: Training features (as the wrapped estimator expects).
            y: Training labels.

        Returns:
            ``self``, fitted.
        """
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X: object) -> np.ndarray:
        """Return the minimum-expected-cost emotion per row (rather than the most probable)."""
        return _min_cost_labels(self.estimator_.predict_proba(X), self.classes_, self.cost_power)

    def predict_proba(self, X: object) -> np.ndarray:
        """Delegate to the wrapped classifier's probability estimates (unchanged)."""
        return self.estimator_.predict_proba(X)


def _min_cost_labels(proba: np.ndarray, classes: np.ndarray,
                     cost_power: float = COST_POWER) -> np.ndarray:
    """Pick each row's minimum-expected-cost label under the wheel cost matrix (Bayes decision; section 5.3).

    Given per-row class probabilities ``proba`` (columns aligned to ``classes``), returns for each
    row ``argmin_i Sum_j proba[j]*distance(classes[i], classes[j])**cost_power`` - the label whose
    expected (convex) wheel distance to the probable truth is smallest. The cost matrix is symmetric,
    so the expected costs are simply ``proba @ cost_matrix``. Unlike ``argmax`` over ``proba``, this
    favours an emotion *central* to the row's likely classes, trading a little accuracy for graceful
    (near-miss) errors; a ``cost_power > 1`` sharpens that pull away from opposite emotions.

    Args:
        proba: Row-wise class probabilities, shape ``(n_rows, len(classes))``, columns per ``classes``.
        classes: The class labels in the column order of ``proba``.
        cost_power: Exponent for the wheel-distance cost (``1`` raw, ``> 1`` convex).

    Returns:
        A 1-D array of chosen labels, one per row, drawn from ``classes``.
    """
    costs = cost_matrix_for(classes, power=cost_power)
    expected_cost = proba @ costs  # symmetric costs => [row, i] = Sum_j proba[row, j]*distance(i, j)**p
    return classes[expected_cost.argmin(axis=1)]


__all__ = ["EmotionClassifier", "CostMinimizingClassifier"]
