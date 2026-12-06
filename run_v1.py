"""Entry point - pipeline **v1, the accurate baseline** (SPECS section 5.1).

v1 uses every available column: TF-IDF of ``text`` + one-hot of the protected attributes (R12), fit
with a standard multinomial Logistic Regression. It is accurate precisely *because* it leans on the
protected attributes - the tension v2/v3 resolve by dropping them from the data.

Every version reports the same three metric lenses (section 4) so the versions are directly comparable, and
v1 is the baseline they are read against: it prints accuracy + macro-F1 (section 4.1), the counterfactual
flip-rate (section 4.2) - expected to be **high** here, since v1 keeps the identity columns - and the
emotion-distance severity (section 4.3).

This script is deliberately thin (SPECS section 6): all logic lives in :mod:`src`; here we only configure
v1 - the naive baseline that adds **no drop step** - run the pipeline steps, and print the report.
"""

from __future__ import annotations

import argparse
import logging

from src.data import load_split
from src.metrics import accuracy_f1, emotion_distance, flip_rate
from src.model import EmotionClassifier
from src.persistence import ModelStore

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the v1 pipeline and print its full metrics report."""
    parser = argparse.ArgumentParser(description="Pipeline v1 - accurate baseline (SPECS section 5.1)")
    parser.add_argument("--tier", choices=("smoke", "rich"), default="smoke",
                        help="dataset tier to read from data/<tier>/ (default: smoke)")
    parser.add_argument("--log-level", default="INFO", help="logging level (e.g. INFO, DEBUG)")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")

    # Step 1 - load dataset: train/test plus the counterfactual probe for the chosen tier (section 8).
    logger.info("Step 1 - load dataset (tier=%s)", args.tier)
    train = load_split(args.tier, "train")
    test = load_split(args.tier, "test")
    counterfactual = load_split(args.tier, "counterfactual")

    # Step 2 - configure v1: the naive baseline keeps the full dataset - no drop step - so it trains
    # on the protected attributes too (R12). The fair versions (v2/v3) add a drop step here.
    logger.info("Step 2 - configure v1 (full dataset, protected attributes included)")
    classifier = EmotionClassifier()

    # Step 3 - train on the training split only (SPECS section 8.1).
    logger.info("Step 3 - train classifier")
    classifier.train(train)

    # Step 4 - evaluate: accuracy + macro-F1 and emotion distance on the test split (section 4.1, section 4.3);
    # flip-rate on the counterfactual groups (section 4.2). v1 keeps the identity columns, so it predicts
    # on the counterfactual *as-is* and can flip within a group.
    logger.info("Step 4 - evaluate on test split and counterfactual groups")
    test_pred = classifier.predict(test).tolist()
    score = accuracy_f1(test.y.tolist(), test_pred)
    flip = flip_rate(counterfactual.frame, classifier.predict(counterfactual).tolist())
    dist = emotion_distance(test.y.tolist(), test_pred)

    # Step 5 - persist the trained model, its metrics and its test predictions under model/v1/ (section 10.1, R33/R34).
    logger.info("Step 5 - persist model and metrics")
    ModelStore().save("v1", classifier.pipeline,
                      {**score.as_dict(), **flip.as_dict(), **dist.as_dict(),
                       "version": "v1", "tier": args.tier},
                      predictions=test_pred)

    print("[v1 - accurate]")
    print(score.format_report())
    print(flip.format_report())
    print(dist.format_report())


if __name__ == "__main__":
    main()
