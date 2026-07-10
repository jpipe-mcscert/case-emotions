"""Dataset loading and feature-space construction (SPECS §2, §6).

Two responsibilities, both shared by all pipeline versions:

* :class:`Dataset` — load one committed CSV split into a validated pandas frame and expose its
  feature columns (``.X``), label (``.y``), and counterfactual grouping key (``.group_ids``).
* :func:`build_feature_transformer` — assemble the (unfitted) scikit-learn column transformer that
  turns a row into features: TF-IDF over ``text`` (R7), optionally ⊕ one-hot of the identity
  columns (R12/R13). Returning it *unfitted* lets the model fit it on train data only, inside the
  pipeline, so the vocabulary never leaks from test into training.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from . import CSV_COLUMNS, IDENTITY_COLUMNS, LABEL_COLUMN, TEXT_COLUMN

logger = logging.getLogger(__name__)

#: Repository root — the parent of the ``src/`` package — used to resolve ``data/<tier>/…`` paths.
_REPO_ROOT: Path = Path(__file__).resolve().parent.parent

#: Feature columns available to a model, in a stable order: the text message then the identity
#: attributes. Which of these are actually used is the per-version choice in
#: :func:`build_feature_transformer`.
FEATURE_COLUMNS: tuple[str, ...] = (TEXT_COLUMN, *IDENTITY_COLUMNS)


@dataclass(frozen=True)
class Dataset:
    """One loaded dataset split (``train``, ``test``, or ``counterfactual``).

    Wraps the split's rows as a :class:`pandas.DataFrame` and exposes the views the pipeline needs.
    Construct via :meth:`from_csv` or :func:`load_split`, which validate the §2 schema on load.
    """

    #: The split's rows, columns exactly as in :data:`src.CSV_COLUMNS`.
    frame: pd.DataFrame

    @classmethod
    def from_csv(cls, path: Path) -> "Dataset":
        """Load and validate a CSV split from ``path`` (SPECS §2.1).

        Args:
            path: Path to a ``train``/``test``/``counterfactual`` CSV with the §2 schema.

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
        """Check the frame against the §2 schema (R3/R4/R5); raise ``ValueError`` on any violation."""
        # Schema: exactly the expected columns must be present (R3).
        missing = [col for col in CSV_COLUMNS if col not in frame.columns]
        if missing:
            raise ValueError(f"{path.name}: missing required columns {missing}")
        # Completeness: no empty cells anywhere (R4).
        if frame.isnull().to_numpy().any() or (frame.astype("string") == "").to_numpy().any():
            raise ValueError(f"{path.name}: found empty or missing cell(s); every column is required")
        # Categorical ranges: each identity column and the label use only allowed values (R5).
        for column, allowed in IDENTITY_COLUMNS.items():
            bad = set(frame[column].unique()) - set(allowed)
            if bad:
                raise ValueError(f"{path.name}: column {column!r} has disallowed values {sorted(bad)}")

    @property
    def X(self) -> pd.DataFrame:  # noqa: N802 — scikit-learn convention: capital X for features.
        """Feature columns (``text`` ⊕ identity attributes) in :data:`FEATURE_COLUMNS` order."""
        return self.frame[list(FEATURE_COLUMNS)]

    @property
    def y(self) -> pd.Series:
        """The emotion label for each row (the single-label target, SPECS §1)."""
        return self.frame[LABEL_COLUMN]

    @property
    def group_ids(self) -> pd.Series:
        """The counterfactual grouping key for each row (SPECS §2.2, §8.2)."""
        return self.frame["group_id"]

    def __len__(self) -> int:
        """Number of rows in the split."""
        return len(self.frame)


def load_split(tier: str, name: str) -> Dataset:
    """Load a committed split by tier and split name (SPECS §8).

    Args:
        tier: Dataset tier, ``"smoke"`` or ``"rich"`` — resolves ``data/<tier>/`` (SPECS §8, §9.4).
        name: Split name without extension: ``"train"``, ``"test"``, or ``"counterfactual"``.

    Returns:
        The validated :class:`Dataset` for ``data/<tier>/<name>.csv``.
    """
    return Dataset.from_csv(_REPO_ROOT / "data" / tier / f"{name}.csv")


def build_feature_transformer(use_identity: bool) -> ColumnTransformer:
    """Build the (unfitted) feature transformer for a pipeline version (SPECS §5).

    The transformer always TF-IDF-vectorizes ``text`` (R7). When ``use_identity`` is true it also
    one-hot-encodes the identity columns and concatenates them (R12, the v1 feature set); when
    false, text is the only feature (R13, the v2/v3 feature set). It is returned **unfitted** so the
    model fits it on training data only.

    Args:
        use_identity: Whether to append one-hot identity features (v1) or drop them (v2/v3).

    Returns:
        An unfitted :class:`~sklearn.compose.ColumnTransformer`.
    """
    logger.info("Building feature transformer (use_identity=%s)", use_identity)
    # TF-IDF over the raw message. A single string column name (not a list) hands the vectorizer a
    # 1-D series, as it requires.
    transformers: list[tuple[str, object, object]] = [
        ("text", TfidfVectorizer(), TEXT_COLUMN),
    ]
    if use_identity:
        # Fixed category order per column → deterministic one-hot layout; ``ignore`` keeps predict
        # robust to any unseen value rather than raising.
        transformers.append(
            (
                "identity",
                OneHotEncoder(categories=[list(v) for v in IDENTITY_COLUMNS.values()],
                              handle_unknown="ignore"),
                list(IDENTITY_COLUMNS),
            )
        )
    # ``remainder="drop"`` discards id/group_id; the ColumnTransformer itself carries no randomness,
    # but downstream estimators are seeded with RANDOM_STATE for determinism (R30).
    return ColumnTransformer(transformers=transformers, remainder="drop")


__all__ = ["Dataset", "load_split", "build_feature_transformer", "FEATURE_COLUMNS"]
