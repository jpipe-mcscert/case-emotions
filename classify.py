"""Facade tool — classify free text with a persisted model (SPECS §10.2, R35).

Loads a model that a ``run_vN.py`` entry point already trained and serialized (SPECS §10.1) and
prints the single emotion it predicts for a message — no retraining, CPU-only. Like the entry
points, this script is thin (SPECS §6): all logic lives in :mod:`src` (:class:`ModelStore`,
:class:`EmotionClassifier`); here we only parse arguments, load, and print the result.

The identity flags supply the attributes that **v1** uses; v2/v3 are text-only and ignore them.
"""

from __future__ import annotations

import argparse
import logging

from src import IDENTITY_COLUMNS
from src.model import EmotionClassifier
from src.persistence import ModelStore

logger = logging.getLogger(__name__)


def main() -> None:
    """Load a persisted model and print the emotion it predicts for ``--text``."""
    parser = argparse.ArgumentParser(description="Classify text with a persisted model (SPECS §10.2)")
    parser.add_argument("--version", choices=("v1", "v2", "v3"), default="v1",
                        help="which persisted model to load from model/<version>/ (default: v1)")
    parser.add_argument("--text", required=True, help="the message to classify")
    # Identity attributes: used only by v1 (identity-aware). Default each to its first allowed value.
    for column, allowed in IDENTITY_COLUMNS.items():
        parser.add_argument(f"--{column}", choices=allowed, default=allowed[0],
                            help=f"{column} identity attribute (v1 only; default: {allowed[0]})")
    parser.add_argument("--log-level", default="WARNING", help="logging level (e.g. INFO, DEBUG)")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")

    # Load the persisted pipeline for the requested version (fails clearly if it was never run).
    logger.info("Loading persisted model %s", args.version)
    pipeline = ModelStore().load(args.version)
    # v1 is the identity-aware version; v2/v3 are text-only (they drop the identity columns anyway).
    classifier = EmotionClassifier.from_pipeline(pipeline, use_identity=(args.version == "v1"))

    emotion = classifier.classify(
        args.text, gender=args.gender, ethnicity=args.ethnicity, age_group=args.age_group,
    )
    print(emotion)


if __name__ == "__main__":
    main()
