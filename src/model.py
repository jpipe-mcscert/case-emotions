"""The emotion classifier: TF-IDF + multinomial Logistic Regression (SPECS §3, §5).

One class, :class:`EmotionClassifier`, wraps a scikit-learn :class:`~sklearn.pipeline.Pipeline`
that chains the feature transformer (:func:`src.data.build_feature_transformer`) with a linear
classifier. The three tutorial versions instantiate the *same* class with no configuration: the
classifier simply reacts to the columns its training split exposes. A fair version drops the
protected attributes from the data before training (SPECS §5.2), so its model becomes text-only;
the naive baseline keeps them and gets text ⊕ one-hot. The model never references the "protected"
concept — the fairness decision lives in the entry point, not here (R29).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import Pipeline

from . import RANDOM_STATE, TEXT_COLUMN
from .data import Dataset, build_feature_transformer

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


class EmotionClassifier:
    """A single-label emotion classifier over TF-IDF (⊕ one-hot) features (R7/R8).

    Composes a feature transformer with a multinomial Logistic Regression into one scikit-learn
    pipeline, built at :meth:`train` time from the feature columns present in the training split, so
    fitting the vocabulary and the classifier happens together on training data only. The
    regularization strength ``C`` is chosen by cross-validation over :data:`C_GRID`
    (:class:`~sklearn.linear_model.LogisticRegressionCV`), using the *same* grid and folds for every
    version so v1/v2/v3 stay comparable. Determinism is fixed via ``random_state`` and unshuffled
    stratified folds (R30).
    """

    def __init__(self, random_state: int = RANDOM_STATE) -> None:
        """Configure the classifier.

        The pipeline is built later, in :meth:`train`, once the training columns are known.

        Args:
            random_state: Seed for the classifier, fixed for reproducibility (R30).
        """
        self.random_state = random_state
        self.pipeline: Pipeline | None = None

    def _build_pipeline(self, categorical_columns: list[str]) -> Pipeline:
        """Compose the feature transformer (for the given categorical columns) with the classifier."""
        # LogisticRegressionCV cross-validates C over C_GRID and refits on the full training split;
        # it is multinomial for multiclass targets under the default L-BFGS solver (R8).
        return Pipeline(
            steps=[
                ("features", build_feature_transformer(categorical_columns)),
                ("classifier", LogisticRegressionCV(
                    Cs=list(C_GRID), cv=CV_FOLDS, scoring="accuracy",
                    max_iter=_MAX_ITER, random_state=self.random_state,
                )),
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
        therefore yields a text-only model.

        Args:
            dataset: The ``train`` split to fit on.

        Returns:
            ``self``, fitted, to allow chaining.
        """
        categorical_columns = [col for col in dataset.X.columns if col != TEXT_COLUMN]
        logger.info("Training classifier on %d rows (categorical_columns=%s)",
                    len(dataset), categorical_columns)
        self.pipeline = self._build_pipeline(categorical_columns)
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


__all__ = ["EmotionClassifier"]
