"""Facade tool - classify free text with a persisted model (SPECS section 10.2, R35).

Loads a model that a ``run_vN.py`` entry point already trained and serialized (SPECS section 10.1) and
prints the single emotion it predicts for a message - no retraining, CPU-only. Like the entry
points, this script is thin (SPECS section 6): all logic lives in :mod:`src` (:class:`ModelStore`,
:class:`EmotionClassifier`); here we only parse arguments, load, and print the result.

It is **version-agnostic**: the only inputs are which model to load and the text to classify. It
knows nothing about the model's feature columns - a v1/v2/v3 model uses whatever it was trained on.
"""

from __future__ import annotations

import argparse
import logging

from src.model import EmotionClassifier
from src.persistence import ModelStore

logger = logging.getLogger(__name__)


def main() -> None:
    """Load a persisted model and print the emotion it predicts for ``--text``."""
    parser = argparse.ArgumentParser(description="Classify text with a persisted model (SPECS section 10.2)")
    parser.add_argument("--version", choices=("v1", "v2", "v3"), default="v1",
                        help="which persisted model to load from model/<version>/ (default: v1)")
    parser.add_argument("--text", required=True, help="the message to classify")
    parser.add_argument("--log-level", default="WARNING", help="logging level (e.g. INFO, DEBUG)")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")

    # Load the persisted pipeline for the requested version (fails clearly if it was never run).
    logger.info("Loading persisted model %s", args.version)
    pipeline = ModelStore().load(args.version)
    classifier = EmotionClassifier.from_pipeline(pipeline)

    print(classifier.classify(args.text))


if __name__ == "__main__":
    main()
