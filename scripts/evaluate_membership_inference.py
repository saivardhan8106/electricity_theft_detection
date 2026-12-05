import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_detection import (
    load_dataset,
    predict_probabilities,
)

from scripts.evaluate_client_level import (
    load_checkpoint,
)

from evaluation.membership_inference import (
    run_membership_inference,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "evaluation"
    / "privacy"
    / "membership_inference"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model-name",
        required=True,
    )

    parser.add_argument(
        "--dp-compatible",
        action="store_true",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 2026],
    )

    parser.add_argument(
        "--output-name",
        required=True,
    )

    args = parser.parse_args()

    output = OUTPUT_DIR / args.output_name

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    X_train, y_train = load_dataset(
        DATA_DIR / "train.npz"
    )

    X_test, y_test = load_dataset(
        DATA_DIR / "test.npz"
    )

    with np.load(
        DATA_DIR / "train.npz",
        allow_pickle=False,
    ) as data:

        train_ids = set(data["consumer_ids"])

    with np.load(
        DATA_DIR / "test.npz",
        allow_pickle=False,
    ) as data:

        test_ids = set(data["consumer_ids"])

    if train_ids & test_ids:
        raise ValueError(
            "Training and test consumers overlap."
        )

    print("Loading checkpoint...")

    model = load_checkpoint(
        args.checkpoint,
        args.dp_compatible,
    )

    print("Generating training predictions...")

    train_scores = predict_probabilities(
        model,
        X_train,
        batch_size=args.batch_size,
    )

    print("Generating test predictions...")

    test_scores = predict_probabilities(
        model,
        X_test,
        batch_size=args.batch_size,
    )

    results = []

    for seed in args.seeds:

        print(
            f"Running membership inference: seed={seed}"
        )

        rows = run_membership_inference(
            y_train,
            train_scores,
            y_test,
            test_scores,
            seed=seed,
        )

        results.extend([
            {
                "model": args.model_name,
                "checkpoint": str(args.checkpoint),
                **row,
            }
            for row in rows
        ])

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    df = pd.DataFrame(results)

    df.to_csv(
        output / "attack_metrics.csv",
        index=False,
    )

    summary = (
        df.groupby([
            "model",
            "attack_method",
            "scope",
        ])[[
            "attack_roc_auc",
            "attack_accuracy",
            "attack_balanced_accuracy",
            "attack_advantage",
            "attack_tpr",
            "attack_fpr",
            "tpr_at_fpr_001",
            "tpr_at_fpr_01",
        ]]
        .agg(["mean", "std", "count"])
    )

    summary.to_csv(
        output / "attack_summary.csv"
    )

    report = {
        "model": args.model_name,
        "checkpoint": str(args.checkpoint),
        "attack_seeds": args.seeds,
        "num_training_consumers": int(len(y_train)),
        "num_test_consumers": int(len(y_test)),
        "threat_model": "black_box",
        "class_matched": True,
        "calibration_fraction": 0.3,
        "results": results,
    }

    (output / "attack_report.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nMembership inference completed.")
    print(f"Results saved to: {output}")
    print(f"Attack records: {len(df)}")


if __name__ == "__main__":
    main()