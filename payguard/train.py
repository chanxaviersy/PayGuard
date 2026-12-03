"""Training entry point.

Usage::

    python -m payguard.train --transactions 50000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from payguard.features import FEATURE_NAMES
from payguard.model import feature_importance, save_model, train, write_report
from payguard.policy import Policy

ARTIFACT_DIR = Path("artifacts")


def main() -> None:
    """Train the detector, evaluate it, and persist the artefacts."""
    parser = argparse.ArgumentParser(description="Train the PayGuard fraud detector")
    parser.add_argument("--transactions", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--output", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args()

    print(f"Generating {args.transactions} transactions and training...")
    (
        model,
        report,
        baseline,
        _,
        x_test,
        y_test,
        feature_names,
        scaler,
    ) = train(n_transactions=args.transactions, seed=args.seed)

    print("\nModel performance")
    print("-" * 52)
    for key in ("precision", "recall", "f1", "roc_auc", "average_precision"):
        print(f"  {key:<22} {getattr(report, key):.4f}")

    if baseline is not None:
        print("\nLinear baseline")
        print("-" * 52)
        for key in ("precision", "recall", "f1", "roc_auc"):
            print(f"  {key:<22} {getattr(baseline, key):.4f}")

    policy, threshold = Policy().tune(
        args.target_recall,
        list(model.predict_proba(x_test)[:, 1]),
        list(y_test),
    )
    print(f"\nBlock threshold tuned to {threshold:.4f} for recall >= {args.target_recall}")

    importance = feature_importance(model, feature_names, x_test, y_test)
    print("\nTop features")
    print("-" * 52)
    for name, weight in importance[:10]:
        print(f"  {name:<32} {weight:.4f}")

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": report.to_dict(),
        "baseline": baseline.to_dict() if baseline is not None else None,
        "tuned_block_threshold": threshold,
        "target_recall": args.target_recall,
        "feature_importance": dict(importance),
        "feature_names": list(FEATURE_NAMES),
        "n_transactions": args.transactions,
        "seed": args.seed,
    }
    write_report(args.output / "evaluation.json", payload)

    metadata = {
        "block_threshold": policy.block_threshold,
        "challenge_threshold": policy.challenge_threshold,
        "review_threshold": policy.review_threshold,
        "feature_names": list(FEATURE_NAMES),
        "scaler": scaler,
    }
    save_model(args.output / "model.joblib", model, metadata)
    print(f"Wrote {args.output / 'evaluation.json'}")
    print(f"Wrote {args.output / 'model.joblib'}")


if __name__ == "__main__":
    main()
