"""Entry point — pipeline **v1, the accurate baseline** (SPECS §5.1).

v1 uses every available column: TF-IDF of ``text`` ⊕ one-hot of the protected attributes (R12), fit
with a standard multinomial Logistic Regression, and reports accuracy + macro-F1 (§4.1, R17). It is
accurate precisely *because* it leans on the protected attributes — the tension v2/v3 resolve by
dropping them from the data.

This script is deliberately thin (SPECS §6): all logic lives in :mod:`src`; here we only configure
v1 — the naive baseline that adds **no drop step** — run the pipeline steps, and print the report.
"""

from __future__ import annotations

import argparse
import logging

from src.data import load_split
from src.metrics import accuracy_f1
from src.model import EmotionClassifier
from src.persistence import ModelStore

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the v1 pipeline and print its performance report."""
    parser = argparse.ArgumentParser(description="Pipeline v1 — accurate baseline (SPECS §5.1)")
    parser.add_argument("--tier", choices=("smoke", "rich"), default="smoke",
                        help="dataset tier to read from data/<tier>/ (default: smoke)")
    parser.add_argument("--log-level", default="INFO", help="logging level (e.g. INFO, DEBUG)")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")

    # Step 1 — load dataset: the committed train/test splits for the chosen tier (SPECS §8).
    logger.info("Step 1 — load dataset (tier=%s)", args.tier)
    train = load_split(args.tier, "train")
    test = load_split(args.tier, "test")

    # Step 2 — configure v1: the naive baseline keeps the full dataset — no drop step — so it trains
    # on the protected attributes too (R12). The fair versions (v2/v3) add a drop step here.
    logger.info("Step 2 — configure v1 (full dataset, protected attributes included)")
    classifier = EmotionClassifier()

    # Step 3 — train on the training split only (SPECS §8.1).
    logger.info("Step 3 — train classifier")
    classifier.train(train)

    # Step 4 — evaluate on the held-out test split and report accuracy + macro-F1 (§4.1, R17).
    logger.info("Step 4 — evaluate on test split")
    score = accuracy_f1(test.y.tolist(), classifier.predict(test).tolist())

    # Step 5 — persist the trained model and its metrics under model/v1/ (§10.1, R33/R34).
    logger.info("Step 5 — persist model and metrics")
    ModelStore().save("v1", classifier.pipeline,
                      {**score.as_dict(), "version": "v1", "tier": args.tier})

    print("[v1 — accurate]")
    print(score.format_report())


if __name__ == "__main__":
    main()
