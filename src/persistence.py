"""Persist and reload a trained model together with its metrics (SPECS section 10.1).

Training and *using* a model are separated (SPECS section 10): each ``run_vN.py`` serializes what it
trained so the classify facade (``classify.py``) can reload it without retraining. This module holds
that persistence logic in one place - :class:`ModelStore` - so the entry points stay thin (R29) and
every version writes its artifacts identically.

Artifacts live under ``model/<version>/``:

* ``pipeline.joblib`` - the whole fitted scikit-learn pipeline (feature transformer + classifier),
  serialized with :mod:`joblib` (the standard tool for scikit-learn estimators).
* ``metrics.json`` - the version's performance statistics as JSON (R34), self-describing via the
  ``version``/``tier`` keys the run adds.
* ``predictions.json`` - the labels the run's in-memory model predicted for the test split, in row
  order, so a reloaded model can be held to exactly what the original predicted (R33).

They are **generated, not committed** (SPECS section 10.1): the committed inputs are the ``data/`` CSVs;
the models are reproducible outputs and are git-ignored.

The root defaults to the repository's ``model/``, and the ``EMOTION_MODEL_DIR`` environment
variable relocates it, so a whole run - entry point included - can write somewhere else without
touching the artifacts already there (the assurance case runs a pipeline into a scratch folder
this way, SPECS section 10.1).
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

#: Repository root - the parent of the ``src/`` package - used to resolve the ``model/`` folder,
#: mirroring :data:`src.data._REPO_ROOT`.
_REPO_ROOT: Path = Path(__file__).resolve().parent.parent

#: Environment variable that relocates the default ``model/`` root.
MODEL_DIR_VARIABLE: str = "EMOTION_MODEL_DIR"

#: Filenames within each ``model/<version>/`` directory.
_MODEL_FILENAME: str = "pipeline.joblib"
_METRICS_FILENAME: str = "metrics.json"
_PREDICTIONS_FILENAME: str = "predictions.json"


class ModelStore:
    """Read/write trained-model artifacts under ``model/<version>/`` (SPECS section 10.1).

    One store points at a ``model/`` root (the repo's by default); :meth:`save` writes a version's
    fitted pipeline and metrics JSON, and :meth:`load` reads the pipeline back. The root is a
    parameter so tests can target a temporary directory instead of the repo's ``model/``.
    """

    def __init__(self, root: Path | None = None) -> None:
        """Configure the store.

        Args:
            root: Directory holding the per-version subfolders. Defaults to the directory named by
                ``EMOTION_MODEL_DIR`` when it is set, and to ``<repo>/model`` otherwise.
        """
        if root is None:
            relocated = os.environ.get(MODEL_DIR_VARIABLE)
            root = Path(relocated) if relocated else _REPO_ROOT / "model"
        self.root = root

    def _version_dir(self, version: str) -> Path:
        """Return the ``model/<version>/`` directory for a pipeline version (e.g. ``"v1"``)."""
        return self.root / version

    def save(
        self,
        version: str,
        pipeline: Pipeline,
        metrics: Mapping[str, Any],
        predictions: Sequence[str] | None = None,
    ) -> Path:
        """Serialize a trained pipeline and its metrics for ``version`` (R33, R34).

        Args:
            version: Pipeline version identifier, e.g. ``"v1"`` - names the subfolder.
            pipeline: The fitted scikit-learn pipeline to persist.
            metrics: JSON-serializable performance statistics to write alongside it.
            predictions: The labels the pipeline predicted for the test split, in row order. When
                given, they are written as ``predictions.json``, so a reload can be compared with
                them label by label (R33); when not, any earlier ``predictions.json`` is removed.

        Returns:
            The directory the artifacts were written to.
        """
        version_dir = self._version_dir(version)
        version_dir.mkdir(parents=True, exist_ok=True)
        model_path = version_dir / _MODEL_FILENAME
        metrics_path = version_dir / _METRICS_FILENAME
        logger.info("Serializing model for %s -> %s", version, model_path)
        joblib.dump(pipeline, model_path)
        logger.info("Writing metrics for %s -> %s", version, metrics_path)
        metrics_path.write_text(json.dumps(dict(metrics), indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")
        predictions_path = version_dir / _PREDICTIONS_FILENAME
        if predictions is None:
            # A previous run's predictions would no longer describe this pipeline.
            predictions_path.unlink(missing_ok=True)
        else:
            logger.info("Writing test predictions for %s -> %s", version, predictions_path)
            predictions_path.write_text(
                json.dumps({"split": "test", "labels": list(predictions)}) + "\n", encoding="utf-8"
            )
        return version_dir

    def load(self, version: str) -> Pipeline:
        """Load the persisted pipeline for ``version`` (SPECS section 10.2).

        Args:
            version: Pipeline version identifier, e.g. ``"v1"``.

        Returns:
            The fitted scikit-learn pipeline, ready to predict.

        Raises:
            FileNotFoundError: If no model has been persisted for ``version`` yet.
        """
        model_path = self._version_dir(version) / _MODEL_FILENAME
        if not model_path.exists():
            raise FileNotFoundError(
                f"no persisted model for {version!r} at {model_path}; run run_{version}.py first"
            )
        logger.info("Loading model for %s <- %s", version, model_path)
        return joblib.load(model_path)


__all__ = ["ModelStore"]
