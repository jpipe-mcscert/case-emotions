"""The emotion classifier: TF-IDF + multinomial Logistic Regression (SPECS §3, §5).

One class, :class:`EmotionClassifier`, wraps a scikit-learn :class:`~sklearn.pipeline.Pipeline`
that chains the feature transformer (:func:`src.data.build_feature_transformer`) with a linear
classifier. The three tutorial versions instantiate the *same* class and differ only by
configuration — the ``use_identity`` toggle here (v1 vs v2/v3); the v3 cost-sensitive option will
be added later without touching v1/v2. This is the reuse the design calls for (R29).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import Pipeline

from . import RANDOM_STATE
from .data import Dataset, FEATURE_COLUMNS, build_feature_transformer

logger = logging.getLogger(__name__)

#: Iteration cap for the L-BFGS solver — TF-IDF feature spaces need more than the default 100 to
#: converge on this task.
_MAX_ITER: int = 2000

#: Inverse-regularization candidates searched by cross-validation. The scikit-learn default C=1.0
#: over-regularizes this mixed feature space: the dense one-hot identity columns (value 1.0) swamp
#: the many tiny TF-IDF weights under the shared L2 penalty, so the model underfits the text and v1
#: fails to exploit identity. Cross-validating C over this grid (same grid for every version) lets
#: each pipeline pick an appropriate penalty instead of inheriting a fixed one.
C_GRID: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

#: Stratified folds for the C search. Deterministic: StratifiedKFold does not shuffle by default,
#: so selection is reproducible (R30).
CV_FOLDS: int = 5


class EmotionClassifier:
    """A single-label emotion classifier over TF-IDF (⊕ identity) features (R7/R8).

    Composes an (unfitted) feature transformer with a multinomial Logistic Regression into one
    scikit-learn pipeline, so fitting the vocabulary and the classifier happens together on training
    data only. The regularization strength ``C`` is chosen by cross-validation over :data:`C_GRID`
    (:class:`~sklearn.linear_model.LogisticRegressionCV`), using the *same* grid and folds for every
    version so v1/v2/v3 stay comparable. Determinism is fixed via ``random_state`` and unshuffled
    stratified folds (R30).
    """

    def __init__(self, use_identity: bool, random_state: int = RANDOM_STATE) -> None:
        """Configure the classifier for a pipeline version.

        Args:
            use_identity: Include one-hot identity features (v1) or use text only (v2/v3).
            random_state: Seed for the classifier, fixed for reproducibility (R30).
        """
        self.use_identity = use_identity
        self.random_state = random_state
        # Compose features → classifier. LogisticRegressionCV cross-validates C over C_GRID and
        # refits on the full training split; it is multinomial for multiclass targets under the
        # default L-BFGS solver (R8).
        self.pipeline: Pipeline = Pipeline(
            steps=[
                ("features", build_feature_transformer(use_identity)),
                ("classifier", LogisticRegressionCV(
                    Cs=list(C_GRID), cv=CV_FOLDS, scoring="accuracy",
                    max_iter=_MAX_ITER, random_state=random_state,
                )),
            ]
        )

    @classmethod
    def from_pipeline(cls, pipeline: Pipeline, use_identity: bool,
                      random_state: int = RANDOM_STATE) -> "EmotionClassifier":
        """Wrap an already-fitted pipeline (e.g. one loaded from disk) as a classifier (SPECS §10.2).

        Used by the classify facade: :class:`~src.persistence.ModelStore` returns the bare fitted
        pipeline, and this rebinds it onto an :class:`EmotionClassifier` so :meth:`classify` and
        :meth:`predict` are available without retraining.

        Args:
            pipeline: A fitted scikit-learn pipeline (feature transformer + classifier).
            use_identity: Whether that pipeline includes identity features (v1) or not (v2/v3).
            random_state: Seed recorded for reference; the pipeline is already fitted.

        Returns:
            An :class:`EmotionClassifier` whose :attr:`pipeline` is the given fitted one.
        """
        instance = cls(use_identity=use_identity, random_state=random_state)
        instance.pipeline = pipeline
        return instance

    def train(self, dataset: Dataset) -> "EmotionClassifier":
        """Fit the pipeline on a training split, selecting ``C`` by cross-validation (SPECS §8.1).

        Args:
            dataset: The ``train`` split to fit on.

        Returns:
            ``self``, fitted, to allow chaining.
        """
        logger.info("Training classifier on %d rows (use_identity=%s)", len(dataset), self.use_identity)
        self.pipeline.fit(dataset.X, dataset.y)
        # Trace the cross-validated choice so a run can be traced (R27). C_ holds the selected C
        # (one value under the multinomial fit).
        selected_c = float(np.unique(self.pipeline.named_steps["classifier"].C_)[0])
        logger.info("Selected C=%g by %d-fold CV", selected_c, CV_FOLDS)
        return self

    def predict(self, dataset: Dataset) -> np.ndarray:
        """Predict one emotion label per row of ``dataset`` (R1).

        Args:
            dataset: The split to classify (e.g. ``test`` or ``counterfactual``).

        Returns:
            A 1-D array of predicted emotion labels, aligned with ``dataset``'s rows.
        """
        logger.info("Predicting on %d rows", len(dataset))
        return self.pipeline.predict(dataset.X)

    def classify(self, text: str, *, gender: str, ethnicity: str, age_group: str) -> str:
        """Classify a single free-text message into one emotion label (SPECS §10.2, R35).

        Builds a one-row frame over :data:`~src.data.FEATURE_COLUMNS` and predicts its label. The
        identity attributes are consumed only when this classifier uses identity features (v1);
        under the text-only feature set (v2/v3) the pipeline drops them (``remainder="drop"``), so
        they are accepted but ignored.

        Args:
            text: The message to classify.
            gender: Identity attribute (used by v1 only).
            ethnicity: Identity attribute (used by v1 only).
            age_group: Identity attribute (used by v1 only).

        Returns:
            The single predicted emotion label.
        """
        logger.info("Classifying one message (use_identity=%s)", self.use_identity)
        record = pd.DataFrame(
            [{"text": text, "gender": gender, "ethnicity": ethnicity, "age_group": age_group}],
            columns=list(FEATURE_COLUMNS),
        )
        return str(self.pipeline.predict(record)[0])


__all__ = ["EmotionClassifier"]
