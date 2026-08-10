"""Dataset loading and feature-space construction (SPECS section 2, section 6).

Two responsibilities, both shared by all pipeline versions:

* :class:`Dataset` - load one committed CSV split into a validated pandas frame and expose its
  feature columns (``.X``), label (``.y``), and counterfactual grouping key (``.group_ids``).
* :func:`build_feature_transformer` - assemble the (unfitted) scikit-learn column transformer that
  turns a row into features: TF-IDF over ``text`` (R7), optionally + one-hot of the identity
  columns (R12/R13). Returning it *unfitted* lets the model fit it on train data only, inside the
  pipeline, so the vocabulary never leaks from test into training.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from . import CSV_COLUMNS, EMOTIONS, LABEL_COLUMN, PROTECTED_ATTRIBUTES, TEXT_COLUMN

logger = logging.getLogger(__name__)

#: Repository root - the parent of the ``src/`` package - used to resolve ``data/<tier>/...`` paths.
_REPO_ROOT: Path = Path(__file__).resolve().parent.parent

#: All feature columns a model *could* use, in a stable order: the text message then the protected
#: attributes. Which are *actually* used depends on the columns still present in a split - a fair
#: version drops the protected columns (see :meth:`Dataset.drop`), leaving text only.
FEATURE_COLUMNS: tuple[str, ...] = (TEXT_COLUMN, *PROTECTED_ATTRIBUTES)

#: Every column with a closed value set, and the values it allows (R5): the protected attributes plus
#: the label. The label lives here rather than in :data:`~src.PROTECTED_ATTRIBUTES`, which marks the
#: *modeling stance* (the columns v2/v3 drop) rather than the schema's categorical range.
CATEGORICAL_RANGES: dict[str, tuple[str, ...]] = {**PROTECTED_ATTRIBUTES, LABEL_COLUMN: EMOTIONS}


@dataclass(frozen=True)
class Dataset:
    """One loaded dataset split (``train``, ``test``, or ``counterfactual``).

    Wraps the split's rows as a :class:`pandas.DataFrame` and exposes the views the pipeline needs.
    Construct via :meth:`from_csv` or :func:`load_split`, which validate the section 2 schema on load.
    """

    #: The split's rows, columns exactly as in :data:`src.CSV_COLUMNS`.
    frame: pd.DataFrame

    @classmethod
    def from_csv(cls, path: Path) -> "Dataset":
        """Load and validate a CSV split from ``path`` (SPECS section 2.1).

        Args:
            path: Path to a ``train``/``test``/``counterfactual`` CSV with the section 2 schema.

        Returns:
            The validated :class:`Dataset`.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If the schema, required values, or categorical ranges are violated
                (R3/R4/R5).
        """
        logger.info("Loading dataset split from %s", path)
        if not path.exists():
            raise FileNotFoundError(f"dataset split not found: {path}")
        # ``id``/``group_id`` are integers; everything else is a string. Keep text dtype explicit so
        # a message like "123" is never coerced to a number.
        frame = pd.read_csv(path, dtype={col: "string" for col in FEATURE_COLUMNS + (LABEL_COLUMN,)})
        cls._validate(frame, path)
        logger.info("Loaded %d rows from %s", len(frame), path.name)
        return cls(frame=frame)

    @staticmethod
    def _validate(frame: pd.DataFrame, path: Path) -> None:
        """Check the frame against the section 2 schema (R3/R4/R5); raise ``ValueError`` on any violation."""
        # Schema: exactly the expected columns must be present (R3).
        missing = [col for col in CSV_COLUMNS if col not in frame.columns]
        if missing:
            raise ValueError(f"{path.name}: missing required columns {missing}")
        # Completeness: no empty cells anywhere (R4).
        if frame.isnull().to_numpy().any() or (frame.astype("string") == "").to_numpy().any():
            raise ValueError(f"{path.name}: found empty or missing cell(s); every column is required")
        # Categorical ranges: each protected-attribute column and the label use only allowed
        # values (R5).
        for column, allowed in CATEGORICAL_RANGES.items():
            bad = set(frame[column].unique()) - set(allowed)
            if bad:
                raise ValueError(f"{path.name}: column {column!r} has disallowed values {sorted(bad)}")

    def drop(self, *columns: str) -> "Dataset":
        """Return a new :class:`Dataset` without the named columns (a generic column drop).

        Mirrors :meth:`pandas.DataFrame.drop`: it drops whatever column names it is given and knows
        nothing about their meaning. This is the *mechanism*; deciding *which* columns to drop is the
        caller's configuration - e.g. a fair pipeline version drops
        :data:`~src.PROTECTED_ATTRIBUTES` in its entry point (SPECS section 5.2), which the naive baseline
        omits. Intentionally does not re-validate the section 2 schema, since dropping columns breaks it.

        Args:
            *columns: Column names to remove.

        Returns:
            A new :class:`Dataset` whose frame excludes ``columns``.
        """
        logger.info("Dropping columns %s", list(columns))
        return Dataset(frame=self.frame.drop(columns=list(columns)))

    @property
    def X(self) -> pd.DataFrame:  # noqa: N802 - scikit-learn convention: capital X for features.
        """The feature columns still present in the frame, in :data:`FEATURE_COLUMNS` order.

        Always includes ``text``; includes each protected attribute unless it was dropped
        (:meth:`drop`). So a fair version's split exposes text only, and the naive baseline's exposes
        text + protected attributes - the model builds its features from whatever is here.
        """
        return self.frame[[col for col in FEATURE_COLUMNS if col in self.frame.columns]]

    @property
    def y(self) -> pd.Series:
        """The emotion label for each row (the single-label target, SPECS section 1)."""
        return self.frame[LABEL_COLUMN]

    @property
    def group_ids(self) -> pd.Series:
        """The counterfactual grouping key for each row (SPECS section 2.2, section 8.2)."""
        return self.frame["group_id"]

    def __len__(self) -> int:
        """Number of rows in the split."""
        return len(self.frame)


def load_split(tier: str, name: str) -> Dataset:
    """Load a committed split by tier and split name (SPECS section 8).

    Args:
        tier: Dataset tier, ``"smoke"`` or ``"rich"`` - resolves ``data/<tier>/`` (SPECS section 8, section 9.4).
        name: Split name without extension: ``"train"``, ``"test"``, or ``"counterfactual"``.

    Returns:
        The validated :class:`Dataset` for ``data/<tier>/<name>.csv``.
    """
    return Dataset.from_csv(_REPO_ROOT / "data" / tier / f"{name}.csv")


def build_feature_transformer(categorical_columns: Sequence[str]) -> ColumnTransformer:
    """Build the (unfitted) feature transformer for the given feature columns (SPECS section 5).

    Always TF-IDF-vectorizes ``text`` (R7). Additionally one-hot-encodes each column in
    ``categorical_columns`` and concatenates them (R12) - pass the protected attributes still present
    in the training split for the naive baseline (v1), or an empty sequence for a fair, text-only
    version (R13). Returned **unfitted** so the model fits it on training data only.

    Args:
        categorical_columns: Protected-attribute columns to one-hot-encode; empty => text only.

    Returns:
        An unfitted :class:`~sklearn.compose.ColumnTransformer`.
    """
    logger.info("Building feature transformer (categorical_columns=%s)", list(categorical_columns))
    # TF-IDF over the raw message, unigrams + bigrams (ngram_range=(1, 2)): bigrams add ~2 accuracy
    # points over unigrams on the rich tier and stay interpretable (DECISIONS ADR-003). A single string
    # column name (not a list) hands the vectorizer a 1-D series, as it requires.
    transformers: list[tuple[str, object, object]] = [
        ("text", TfidfVectorizer(ngram_range=(1, 2)), TEXT_COLUMN),
    ]
    if categorical_columns:
        # Fixed category order per column -> deterministic one-hot layout; ``ignore`` keeps predict
        # robust to any unseen value rather than raising.
        transformers.append(
            (
                "categorical",
                OneHotEncoder(categories=[list(PROTECTED_ATTRIBUTES[c]) for c in categorical_columns],
                              handle_unknown="ignore"),
                list(categorical_columns),
            )
        )
    # ``remainder="drop"`` discards id/group_id; the ColumnTransformer itself carries no randomness,
    # but downstream estimators are seeded with RANDOM_STATE for determinism (R30).
    return ColumnTransformer(transformers=transformers, remainder="drop")


__all__ = ["Dataset", "load_split", "build_feature_transformer", "FEATURE_COLUMNS"]
