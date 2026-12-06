"""Entry point - pipeline **v2, the fair version** (SPECS section 5.2).

v2 adds the one step v1 omits: it **removes the protected attributes from the data** before training
(R13), via the generic ``Dataset.drop(*PROTECTED_ATTRIBUTES)``. With those columns gone the model is
text-only and *cannot* lean on identity. Every version reports the same three metric lenses (section 4);
v2's fairness win shows up in the counterfactual flip-rate (section 4.2, R18), which drops to ~0 versus v1
because identical text yields identical predictions within each 27-cell group (SPECS section 8.2).

This script is deliberately thin (SPECS section 6): all logic lives in :mod:`src`; here we only configure
v2 - the fair policy of dropping the protected attributes - run the pipeline steps, and print the
report.
"""

from __future__ import annotations

import argparse
import logging

from src import PROTECTED_ATTRIBUTES
from src.data import load_split
from src.metrics import accuracy_f1, emotion_distance, flip_rate
from src.model import EmotionClassifier
from src.persistence import ModelStore

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the v2 pipeline and print its performance + fairness report."""
    parser = argparse.ArgumentParser(description="Pipeline v2 - fair (SPECS section 5.2)")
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

    # Step 2 - configure v2 (fair): drop the protected attributes from the data - the step v1 omits
    # (R13). The model then trains on text only. Keep the *undropped* counterfactual for the
    # flip-rate's identity columns; predict on its text-only view (row order is preserved, so the
    # predictions line up with the full frame).
    logger.info("Step 2 - configure v2 (drop protected attributes: %s)",
                list(PROTECTED_ATTRIBUTES))
    train = train.drop(*PROTECTED_ATTRIBUTES)
    test = test.drop(*PROTECTED_ATTRIBUTES)
    cf_features = counterfactual.drop(*PROTECTED_ATTRIBUTES)
    classifier = EmotionClassifier()

    # Step 3 - train on the training split only (SPECS section 8.1).
    logger.info("Step 3 - train classifier")
    classifier.train(train)

    # Step 4 - evaluate: accuracy + macro-F1 and emotion distance on test (section 4.1, section 4.3); flip-rate on
    # the CF groups (section 4.2). Predict on the text-only counterfactual view, whose row order matches the
    # full frame the flip-rate groups by.
    logger.info("Step 4 - evaluate on test split and counterfactual groups")
    test_pred = classifier.predict(test).tolist()
    score = accuracy_f1(test.y.tolist(), test_pred)
    flip = flip_rate(counterfactual.frame, classifier.predict(cf_features).tolist())
    dist = emotion_distance(test.y.tolist(), test_pred)

    # Step 5 - persist the trained model, its metrics and its test predictions under model/v2/ (section 10.1, R33/R34).
    logger.info("Step 5 - persist model and metrics")
    ModelStore().save("v2", classifier.pipeline,
                      {**score.as_dict(), **flip.as_dict(), **dist.as_dict(),
                       "version": "v2", "tier": args.tier},
                      predictions=test_pred)

    print("[v2 - fair]")
    print(score.format_report())
    print(flip.format_report())
    print(dist.format_report())


if __name__ == "__main__":
    main()
