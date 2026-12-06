"""Entry point - pipeline **v3, the gracefully-failing version** (SPECS section 5.3).

v3 keeps v2's fair feature set - it drops the protected attributes from the data (R13) so the model
is text-only - and additionally makes the model **cost-sensitive** using a convex transform of the
Plutchik wheel-distance cost matrix (R14): its posteriors are calibrated and it then decides by the
cost-minimizing Bayes rule, which penalizes opposite-emotion errors super-linearly, so when the model
is wrong it prefers a near-miss. Every version reports the same three metric lenses (section 4); v3's
headline gain is a lower **severe-error rate** (section 4.3) - bought at the deliberate cost of some accuracy
and higher mean distance (v2 is already mean-distance-optimal), while its flip-rate stays ~ 0.

This script is deliberately thin (SPECS section 6): all logic lives in :mod:`src`; here we only configure
v3 - drop the protected attributes *and* switch on cost-sensitive training - run the pipeline steps,
and print the report.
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
    """Run the v3 pipeline and print its full metrics report."""
    parser = argparse.ArgumentParser(description="Pipeline v3 - gracefully failing (SPECS section 5.3)")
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

    # Step 2 - configure v3 (fair + graceful): drop the protected attributes as v2 does (R13), and
    # switch on cost-sensitive training (R14). Keep the *undropped* counterfactual for the flip-rate;
    # predict on its text-only view (row order preserved, so predictions line up with the full frame).
    logger.info("Step 2 - configure v3 (drop protected attributes + cost-sensitive training)")
    train = train.drop(*PROTECTED_ATTRIBUTES)
    test = test.drop(*PROTECTED_ATTRIBUTES)
    cf_features = counterfactual.drop(*PROTECTED_ATTRIBUTES)
    classifier = EmotionClassifier(cost_sensitive=True)

    # Step 3 - train on the training split only, cost-sensitively (SPECS section 5.3, section 8.1).
    logger.info("Step 3 - train classifier (cost-sensitive)")
    classifier.train(train)

    # Step 4 - evaluate: accuracy + macro-F1 and emotion distance on test (section 4.1, section 4.3); flip-rate on
    # the CF groups (section 4.2).
    logger.info("Step 4 - evaluate on test split and counterfactual groups")
    test_pred = classifier.predict(test).tolist()
    score = accuracy_f1(test.y.tolist(), test_pred)
    flip = flip_rate(counterfactual.frame, classifier.predict(cf_features).tolist())
    dist = emotion_distance(test.y.tolist(), test_pred)

    # Step 5 - persist the trained model, its metrics and its test predictions under model/v3/ (section 10.1, R33/R34).
    logger.info("Step 5 - persist model and metrics")
    ModelStore().save("v3", classifier.pipeline,
                      {**score.as_dict(), **flip.as_dict(), **dist.as_dict(),
                       "version": "v3", "tier": args.tier},
                      predictions=test_pred)

    print("[v3 - gracefully failing]")
    print(score.format_report())
    print(flip.format_report())
    print(dist.format_report())


if __name__ == "__main__":
    main()
