"""The emotion classifier: TF-IDF + multinomial Logistic Regression (SPECS §3, §5).

One class, :class:`EmotionClassifier`, wraps a scikit-learn :class:`~sklearn.pipeline.Pipeline`
that chains the feature transformer (:func:`src.data.build_feature_transformer`) with a linear
classifier. The tutorial versions differ only by two flags configured in their thin entry points:
the classifier reacts to the columns its training split exposes (a fair version drops the protected
attributes, so its model becomes text-only; the naive baseline keeps them and gets text ⊕ one-hot),
and the ``cost_sensitive`` flag switches on v3's wheel-distance-aware training (SPECS §5.3). The
model never references the "protected" concept — the fairness decision lives in the entry point, not
here (R29).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from . import RANDOM_STATE, TEXT_COLUMN
from .data import Dataset, build_feature_transformer
from .wheel import cost_matrix_for

logger = logging.getLogger(__name__)

#: Iteration cap for the L-BFGS solver — TF-IDF feature spaces need more than the default 100 to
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

#: Minimum expected-cost saving (in wheel-distance units) required before MetaCost relabels a
#: training row (SPECS §5.3). A row is relabeled only when switching to the least-cost emotion saves
#: at least this much expected distance, so noisy near-ties — common when class probabilities are
#: diffuse on little data — do not churn the labels. Half a wheel-step is a deliberately conservative
#: bar: it leaves confident rows untouched and only rewrites those with a clear cost benefit.
RELABEL_COST_MARGIN: float = 0.5


class EmotionClassifier:
    """A single-label emotion classifier over TF-IDF (⊕ one-hot) features (R7/R8).

    Composes a feature transformer with a multinomial Logistic Regression into one scikit-learn
    pipeline, built at :meth:`train` time from the feature columns present in the training split, so
    fitting the vocabulary and the classifier happens together on training data only. The
    regularization strength ``C`` is chosen by cross-validation over :data:`C_GRID`
    (:class:`~sklearn.linear_model.LogisticRegressionCV`), using the *same* grid and folds for every
    version so v1/v2/v3 stay comparable. Determinism is fixed via ``random_state`` and unshuffled
    stratified folds (R30).

    When ``cost_sensitive`` is set (v3, SPECS §5.3), the model becomes wheel-distance-aware on **two**
    fronts so it prefers near-miss mistakes over opposite-emotion ones (R14): (1) training uses
    MetaCost-style relabeling (Domingos, KDD 1999) — before the final fit, each training row whose
    out-of-fold probabilities give a clear expected-cost saving (≥ :data:`RELABEL_COST_MARGIN`) is
    reassigned to the least-cost emotion; and (2) prediction uses the cost-minimizing Bayes decision —
    the classifier is wrapped in a :class:`CostMinimizingClassifier` (so the behaviour persists with
    the fitted pipeline) that outputs ``argmin`` expected wheel-distance rather than ``argmax``
    probability. The relabeling carries the training-time story and grows with data volume; the
    decision rule makes graceful failure robust even on the tiny smoke tier.
    """

    def __init__(self, random_state: int = RANDOM_STATE, cost_sensitive: bool = False) -> None:
        """Configure the classifier.

        The pipeline is built later, in :meth:`train`, once the training columns are known.

        Args:
            random_state: Seed for the classifier, fixed for reproducibility (R30).
            cost_sensitive: When ``True``, train with wheel-distance-aware MetaCost relabeling
                (v3, SPECS §5.3, R14). When ``False`` (v1/v2), train on the true labels as-is.
        """
        self.random_state = random_state
        self.cost_sensitive = cost_sensitive
        self.pipeline: Pipeline | None = None

    def _build_pipeline(self, categorical_columns: list[str],
                        cost_minimizing: bool = False) -> Pipeline:
        """Compose the feature transformer (for the given categorical columns) with the classifier.

        Args:
            categorical_columns: Protected-attribute columns to one-hot-encode (empty ⇒ text only).
            cost_minimizing: When ``True``, wrap the classifier in :class:`CostMinimizingClassifier`
                so ``predict`` returns the least-expected-cost emotion (v3 decisions, SPECS §5.3).
        """
        # LogisticRegressionCV cross-validates C over C_GRID and refits on the full training split;
        # it is multinomial for multiclass targets under the default L-BFGS solver (R8).
        classifier: BaseEstimator = LogisticRegressionCV(
            Cs=list(C_GRID), cv=CV_FOLDS, scoring="accuracy",
            max_iter=_MAX_ITER, random_state=self.random_state,
        )
        if cost_minimizing:
            classifier = CostMinimizingClassifier(classifier)
        return Pipeline(
            steps=[
                ("features", build_feature_transformer(categorical_columns)),
                ("classifier", classifier),
            ]
        )

    @classmethod
    def from_pipeline(cls, pipeline: Pipeline,
                      random_state: int = RANDOM_STATE) -> "EmotionClassifier":
        """Wrap an already-fitted pipeline (e.g. one loaded from disk) as a classifier (SPECS §10.2).

        Used by the classify facade: :class:`~src.persistence.ModelStore` returns the bare fitted
        pipeline, and this rebinds it onto an :class:`EmotionClassifier` so :meth:`classify` and
        :meth:`predict` are available without retraining. The pipeline already encodes which columns
        it uses, so no feature configuration is needed here.

        Args:
            pipeline: A fitted scikit-learn pipeline (feature transformer + classifier).
            random_state: Seed recorded for reference; the pipeline is already fitted.

        Returns:
            An :class:`EmotionClassifier` whose :attr:`pipeline` is the given fitted one.
        """
        instance = cls(random_state=random_state)
        instance.pipeline = pipeline
        return instance

    def train(self, dataset: Dataset) -> "EmotionClassifier":
        """Fit the pipeline on a training split, selecting ``C`` by cross-validation (SPECS §8.1).

        Builds the feature transformer from the columns the split exposes: ``text`` is always
        TF-IDF-vectorized, and every *other* present feature column (i.e. the protected attributes
        that were not dropped) is one-hot-encoded. A split whose protected columns were dropped
        therefore yields a text-only model. When :attr:`cost_sensitive` is set, the fit is on
        MetaCost-relabeled targets rather than the raw labels (SPECS §5.3, R14).

        Args:
            dataset: The ``train`` split to fit on.

        Returns:
            ``self``, fitted, to allow chaining.
        """
        categorical_columns = [col for col in dataset.X.columns if col != TEXT_COLUMN]
        logger.info("Training classifier on %d rows (categorical_columns=%s, cost_sensitive=%s)",
                    len(dataset), categorical_columns, self.cost_sensitive)
        # v3's final model both relabels its targets (MetaCost) and decides by minimum cost (the
        # CostMinimizingClassifier wrapper); v1/v2 train on the true labels and decide by argmax.
        self.pipeline = self._build_pipeline(categorical_columns, cost_minimizing=self.cost_sensitive)
        targets = self._relabel_by_cost(dataset, categorical_columns) \
            if self.cost_sensitive else dataset.y
        self.pipeline.fit(dataset.X, targets)
        # Trace the cross-validated choice so a run can be traced (R27). C_ holds the selected C (one
        # value under the multinomial fit); unwrap the cost-minimizing decision wrapper to reach it.
        classifier = self.pipeline.named_steps["classifier"]
        logreg = getattr(classifier, "estimator_", classifier)
        selected_c = float(np.unique(logreg.C_)[0])
        logger.info("Selected C=%g by %d-fold CV", selected_c, CV_FOLDS)
        return self

    def _relabel_by_cost(self, dataset: Dataset, categorical_columns: list[str]) -> pd.Series:
        """Relabel training targets to minimize expected wheel-distance cost (MetaCost; §5.3, R14).

        Estimates honest class probabilities for each training row with **out-of-fold**
        cross-validated predictions (a fresh plain clone of the pipeline, so the estimate is not the
        model scoring its own training data), then, for each row, compares the expected cost of the
        model's **most-probable** label against the least-cost emotion. A row is reassigned to the
        least-cost emotion only when it beats the model's own top pick by at least
        :data:`RELABEL_COST_MARGIN` expected wheel-distance — so the true label is overridden only
        where a *central* emotion is a clearly safer bet, and confident rows and noisy near-ties are
        left untouched. Deterministic: the folds are unshuffled and the estimator is seeded (R30).

        Args:
            dataset: The ``train`` split whose labels are being reconsidered.
            categorical_columns: The present protected-attribute columns, for the probability model.

        Returns:
            The (partially) relabeled target per row, aligned with ``dataset``'s index.
        """
        logger.info("Cost-sensitive relabeling of %d rows via MetaCost (wheel distance)", len(dataset))
        classes = np.unique(dataset.y)
        proba_estimator = self._build_pipeline(categorical_columns, cost_minimizing=False)
        proba = cross_val_predict(proba_estimator, dataset.X, dataset.y,
                                  cv=CV_FOLDS, method="predict_proba")
        # Expected wheel-distance cost of every candidate label per row (symmetric cost ⇒ proba @ C).
        expected_cost = proba @ cost_matrix_for(classes)
        rows = np.arange(len(expected_cost))
        predicted = proba.argmax(axis=1)          # the model's most-probable label per row
        best = expected_cost.argmin(axis=1)        # the least-expected-cost label per row
        saving = expected_cost[rows, predicted] - expected_cost[rows, best]
        targets = dataset.y.to_numpy().copy()
        relabel = saving >= RELABEL_COST_MARGIN
        targets[relabel] = classes[best[relabel]]
        logger.info("MetaCost relabeled %d/%d rows (cost saving ≥ %.2f)",
                    int(relabel.sum()), len(targets), RELABEL_COST_MARGIN)
        return pd.Series(targets, index=dataset.frame.index, name=dataset.y.name)

    def predict(self, dataset: Dataset) -> np.ndarray:
        """Predict one emotion label per row of ``dataset`` (R1).

        Args:
            dataset: The split to classify (e.g. ``test`` or ``counterfactual``).

        Returns:
            A 1-D array of predicted emotion labels, aligned with ``dataset``'s rows.
        """
        assert self.pipeline is not None, "call train() or from_pipeline() before predict()"
        logger.info("Predicting on %d rows", len(dataset))
        return self.pipeline.predict(dataset.X)

    def classify(self, text: str) -> str:
        """Classify a single free-text message into one emotion label (SPECS §10.2, R35).

        Version-agnostic: it feeds only the message and lets the fitted pipeline use whatever columns
        it was trained on. It reads those columns from the transformer (``feature_names_in_``), puts
        ``text`` in the text column, and leaves any other column blank. A text-only model (v2/v3)
        needs nothing more; the naive baseline's protected-attribute columns receive an unknown
        (blank) value, which its ``OneHotEncoder(handle_unknown="ignore")`` turns into an all-zero
        block — so the prediction is driven by the text either way, with no protected input required.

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


class CostMinimizingClassifier(BaseEstimator, ClassifierMixin):
    """Wrap a probabilistic classifier so ``predict`` returns the least-cost emotion (§5.3, R14).

    A scikit-learn meta-estimator: it fits a wrapped classifier normally, but its ``predict`` outputs
    the Bayes cost-minimizing label — ``argmin_i Σ_j P(j|x)·distance(i, j)`` over the wheel cost
    matrix (:func:`_min_cost_labels`) — instead of the most probable one, so mistakes fall on
    near-miss emotions. Being an estimator, it serializes *inside* the fitted pipeline, so a loaded
    model (the classify facade) keeps making cost-minimizing decisions with no extra wiring (§10).
    Probabilities are passed through unchanged via :meth:`predict_proba`.
    """

    def __init__(self, estimator: BaseEstimator) -> None:
        """Store the classifier to wrap (must expose ``predict_proba`` and ``classes_``).

        Args:
            estimator: The base probabilistic classifier whose decisions are made cost-sensitive.
        """
        self.estimator = estimator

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
        return _min_cost_labels(self.estimator_.predict_proba(X), self.classes_)

    def predict_proba(self, X: object) -> np.ndarray:
        """Delegate to the wrapped classifier's probability estimates (unchanged)."""
        return self.estimator_.predict_proba(X)


def _min_cost_labels(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Pick each row's minimum-expected-cost label under the wheel cost matrix (MetaCost; §5.3).

    Given per-row class probabilities ``proba`` (columns aligned to ``classes``), returns for each
    row ``argmin_i Σ_j proba[j]·distance(classes[i], classes[j])`` — the label whose expected wheel
    distance to the probable truth is smallest. The cost matrix is symmetric, so the expected costs
    are simply ``proba @ cost_matrix``. Unlike ``argmax`` over ``proba``, this favours an emotion
    *central* to the row's likely classes, trading a little accuracy for graceful (near-miss) errors.

    Args:
        proba: Row-wise class probabilities, shape ``(n_rows, len(classes))``, columns per ``classes``.
        classes: The class labels in the column order of ``proba``.

    Returns:
        A 1-D array of chosen labels, one per row, drawn from ``classes``.
    """
    costs = cost_matrix_for(classes)
    expected_cost = proba @ costs  # symmetric costs ⇒ [row, i] = Σ_j proba[row, j]·distance(i, j)
    return classes[expected_cost.argmin(axis=1)]


__all__ = ["EmotionClassifier", "CostMinimizingClassifier"]
