"""Command-line interface: `python -m wine_classifier {train,predict}`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import model as m


def cmd_train(args: argparse.Namespace) -> int:
    result = m.train()
    m.save(result.model, args.model_path)

    print(f"5-fold CV ROC AUC (train split): {result.cv_roc_auc.mean():.3f} ± {result.cv_roc_auc.std():.3f}")
    print(f"Test ROC AUC: {result.test_roc_auc:.3f}")
    print(f"Test F1 (good): {result.test_f1:.3f}\n")
    print(result.report)
    print("Confusion matrix (rows = true, columns = predicted):")
    print("  " + "  ".join(m.LABELS))
    print(result.confusion)
    print(f"\nModel saved to {args.model_path}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    try:
        model = m.load(args.model_path)
        label, p_good = m.predict(model, args.type, args.measurements)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Predicted: {label} (P(good) = {p_good:.3f})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wine_classifier", description="Wine quality classifier (good: quality >= 7)")
    parser.add_argument("--model-path", type=Path, default=m.DEFAULT_MODEL_PATH, help="where the model is stored")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("train", help="train the model and print evaluation metrics").set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="predict whether one wine is good")
    p.add_argument("--type", choices=m.WINE_TYPES, required=True, help="wine type")
    p.add_argument(
        "measurements",
        type=float,
        nargs="+",
        metavar="MEASUREMENT",
        help="physicochemical measurements in this order: " + ", ".join(m.CHEMICAL_FEATURES),
    )
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
