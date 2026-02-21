"""Entry point and CLI for the fraud detection application."""

import argparse
from fraud_detection import (
    detect_upi_fraud,
    detect_debitcard_fraud,
    detect_creditcard_fraud,
    detect_imps_fraud
)
from model_training import train_model


def main():
    parser = argparse.ArgumentParser(description="AI Bank Fraud Detection CLI")
    sub = parser.add_subparsers(dest="command")

    # train command
    train_parser = sub.add_parser("train", help="Train a model from CSV data")
    train_parser.add_argument("--data", default="data/creditcard.csv",
                              help="Path to training CSV")
    train_parser.add_argument("--out", default="models/upi_model.pkl",
                              help="Where to save trained model")

    # score command
    score_parser = sub.add_parser("score", help="Score a sample transaction")
    score_parser.add_argument(
        "--type",
        choices=["upi", "debit", "creditcard", "imps"],
        default="upi",
        help="Transaction type to score"
    )
    score_parser.add_argument("--amount", type=float, default=0.0,
                              help="Transaction amount")
    score_parser.add_argument("--extra", nargs="*", default=[],
                              help="Extra V1..V28 features in order")

    # monitoring command group
    metrics_parser = sub.add_parser("metrics", help="Show metrics from tracker")
    metrics_parser.add_argument("--recent", type=int, nargs="?", const=5,
                                help="Show recent predictions (optional limit)")
    metrics_parser.add_argument("--drift", action="store_true",
                                help="Check for model drift")

    # retrain command
    retrain_parser = sub.add_parser("retrain", help="Run retraining pipeline")
    retrain_parser.add_argument("--feedback", default="data/labeled_feedback.csv",
                                help="Path to labeled feedback CSV for retraining")

    args = parser.parse_args()

    if args.command == "train":
        train_model(data_path=args.data, model_path=args.out)
    elif args.command == "score":
        txn = {f"V{i}": float(args.extra[i-1]) if i-1 < len(args.extra) else 0.0
               for i in range(1, 29)}
        txn["Amount"] = args.amount
        txn["Time"] = 0.0  # placeholder
        
        detectors = {
            "upi": detect_upi_fraud,
            "debit": detect_debitcard_fraud,
            "creditcard": detect_creditcard_fraud,
            "imps": detect_imps_fraud
        }
        detector = detectors.get(args.type)
        if detector:
            is_fraud = detector(txn)
            print(f"[{args.type.upper()}] Fraud? {is_fraud}")
        else:
            print(f"Unknown type: {args.type}")
    elif args.command == "metrics":
        # import here to avoid circular imports
        from metrics_tracker import get_tracker
        tracker = get_tracker()
        if args.recent is not None:
            recent = tracker.get_recent_predictions(args.recent)
            print(recent)
        if args.drift:
            drift_info = tracker.check_drift()
            print(drift_info)
        if args.recent is None and not args.drift:
            print(tracker.get_daily_stats())
    elif args.command == "retrain":
        from retraining import AutoRetrainer
        retrainer = AutoRetrainer()
        result = retrainer.full_retrain_pipeline(labeled_data_path=args.feedback)
        print(result)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
