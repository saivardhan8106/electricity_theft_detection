import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation.client_metrics import (
    compute_client_metrics,
    summarize_all_clients,
    select_max_f1_threshold,
)

from evaluation.detection_metrics import (
    evaluate_detection,
    validate_predictions,
)

from scripts.evaluate_detection import (
    load_dataset,
    make_model,
    predict_probabilities,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

PARTITION_DIR = (
    ROOT / "data" / "client_test_partitions"
)

MODEL_DIR = ROOT / "results" / "models"

OUTPUT_DIR = (
    ROOT / "results" / "evaluation" / "client_level"
)

APPFL_PATTERN = re.compile(
    r"^appfl_clients_(?P<clients>\d+)"
    r"_alpha_(?P<alpha>[\d.]+)"
    r"_mu(?P<mu>[\d.]+)"
    r"_sigma(?P<sigma>[\d.]+)"
    r"_clip(?P<clip>[\d.]+)"
    r"_beta(?P<beta>[\d.]+)"
    r"_gamma(?P<gamma>[\d.]+)"
    r"_r(?P<rounds>\d+)"
    r"_e(?P<epochs>\d+)"
    r"_seed(?P<seed>\d+)"
    r"_(?P<checkpoint_type>best|final)\.pt$"
)


def parse_appfl_filename(path):

    match = APPFL_PATTERN.fullmatch(path.name)

    if match is None:
        return None

    config = match.groupdict()

    for key in [
        "clients",
        "rounds",
        "epochs",
        "seed",
    ]:
        config[key] = int(config[key])

    for key in [
        "alpha",
        "mu",
        "sigma",
        "clip",
        "beta",
        "gamma",
    ]:
        config[key] = float(config[key])

    return config


def load_checkpoint(path, dp_compatible):

    model = make_model(
        dp_compatible=dp_compatible
    )

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    model.eval()

    return model


def load_test_partition(
    num_clients,
    alpha,
    y_test,
):

    path = PARTITION_DIR / (
        f"clients_{num_clients}_alpha_{alpha}.json"
    )

    partition = json.loads(path.read_text())

    dataset_hash = hashlib.sha256(
        (DATA_DIR / "test.npz").read_bytes()
    ).hexdigest()

    if partition["test_dataset_sha256"] != dataset_hash:
        raise ValueError("Test dataset has changed.")

    source_path = (
        ROOT / "data" / "client_partitions"
        / partition["source_partition"]
    )

    source_hash = hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()

    if partition["source_sha256"] != source_hash:
        raise ValueError("Training partition has changed.")

    if partition["num_clients"] != num_clients:
        raise ValueError("Client count mismatch.")

    if len(partition["clients"]) != num_clients:
        raise ValueError("Invalid number of clients.")

    if float(partition["alpha"]) != float(alpha):
        raise ValueError("Alpha mismatch.")

    all_indices = []

    for client in partition["clients"]:

        indices = np.asarray(
            client["test_indices"],
            dtype=int,
        )

        if np.any(indices < 0) or np.any(
            indices >= len(y_test)
        ):
            raise ValueError("Invalid test indices.")

        if len(indices) != client["num_samples"]:
            raise ValueError("Client sample count mismatch.")

        counts = np.bincount(
            y_test[indices],
            minlength=2,
        )

        if counts.tolist() != [
            client["class_counts"]["0"],
            client["class_counts"]["1"],
        ]:
            raise ValueError("Test class count mismatch.")

        all_indices.extend(indices.tolist())

    if not np.array_equal(
        np.sort(all_indices),
        np.arange(len(y_test)),
    ):
        raise ValueError(
            "Test partition has missing or duplicate samples."
        )

    return partition


def evaluate_scores(
    model_name,
    checkpoint,
    config,
    partition,
    y_val,
    val_scores,
    y_test,
    test_scores,
    threshold=None,
    threshold_policy="max_f1",
):

    y_val, val_scores = validate_predictions(
        y_val, val_scores
    )

    y_test, test_scores = validate_predictions(
        y_test, test_scores
    )

    if threshold is None:

        threshold = select_max_f1_threshold(
            y_val,
            val_scores,
        )

    metadata = {
        "model": model_name,
        "checkpoint": str(checkpoint),
        "threshold_policy": threshold_policy,
        "threshold": float(threshold),
        "training_partition_seed": (
            partition["training_partition_seed"]
        ),
        "test_partition_seed": (
            partition["test_partition_seed"]
        ),
        "partition_source_sha256": (
            partition["source_sha256"]
        ),
        **config,
    }

    client_rows = []

    for client in partition["clients"]:

        indices = np.asarray(
            client["test_indices"],
            dtype=int,
        )

        metrics = compute_client_metrics(
            client_id=client["client_id"],
            y_true=y_test[indices],
            y_prob=test_scores[indices],
            threshold=threshold,
        )

        client_rows.append({
            **metadata,
            **metrics,
        })

    summary = summarize_all_clients(client_rows)

    summary_rows = [
        {
            **metadata,
            **metric_summary,
        }
        for metric_summary in summary.values()
    ]

    pooled = evaluate_detection(
        y_test,
        test_scores,
        threshold,
    )

    # Verify confusion matrix consistency.

    for key in ["tp", "tn", "fp", "fn"]:

        client_total = sum(
            row[key] for row in client_rows
        )

        if client_total != pooled["confusion_matrix"][key]:
            raise RuntimeError(
                f"Confusion matrix mismatch: {key}"
            )

    report = {
        "metadata": metadata,
        "pooled_test_metrics": pooled,
        "client_summary": summary,
        "clients": client_rows,
    }

    return client_rows, summary_rows, report


def evaluate_checkpoint(
    checkpoint,
    model_name,
    config,
    partition,
    X_val,
    y_val,
    X_test,
    y_test,
    dp_compatible,
    batch_size,
):

    print(f"\nEvaluating: {checkpoint.name}")

    model = load_checkpoint(
        checkpoint,
        dp_compatible,
    )

    val_scores = predict_probabilities(
        model,
        X_val,
        batch_size=batch_size,
    )

    test_scores = predict_probabilities(
        model,
        X_test,
        batch_size=batch_size,
    )

    return evaluate_scores(
        model_name,
        checkpoint,
        config,
        partition,
        y_val,
        val_scores,
        y_test,
        test_scores,
    )


def discover_appfl_checkpoints():

    checkpoints = []

    for path in sorted(MODEL_DIR.glob("appfl_*.pt")):

        config = parse_appfl_filename(path)

        if config is None:
            continue

        if (
            config["clients"] in [5, 10, 20]
            and config["alpha"] in [0.1, 0.5, 1.0]
            and config["mu"] in [0, 0.01]
            and config["sigma"] == 1.2
            and config["clip"] == 1
            and config["beta"] == 0.9999
            and config["gamma"] == 2
            and config["rounds"] == 10
            and config["epochs"] == 1
            and config["seed"] in [42, 123, 2026]
            and config["checkpoint_type"] == "best"
        ):

            checkpoints.append((path, config))

    if len(checkpoints) != 54:

        raise RuntimeError(
            f"Expected 54 main checkpoints, "
            f"found {len(checkpoints)}."
        )

    return checkpoints


def save_results(
    output_name,
    client_rows,
    summary_rows,
    reports,
):

    output = OUTPUT_DIR / output_name

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    output.mkdir(parents=True)

    clients_df = pd.DataFrame(client_rows)
    summary_df = pd.DataFrame(summary_rows)

    clients_df.to_csv(
        output / "per_client_metrics.csv",
        index=False,
    )

    summary_df.to_csv(
        output / "experiment_summary.csv",
        index=False,
    )

    (output / "fairness_summary.json").write_text(
        json.dumps(
            reports,
            indent=2,
            allow_nan=False,
        )
    )

    print(f"\nSaved results to: {output}")
    print("Client records:", len(clients_df))
    print("Summary records:", len(summary_df))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "single",
            "cached",
            "matrix",
            "baselines",
        ],
        required=True,
    )

    parser.add_argument(
        "--clients",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
    )

    parser.add_argument(
        "--model-name",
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
        "--baseline-manifest",
        type=Path,
    )

    parser.add_argument(
        "--output-name",
        required=True,
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    X_val, y_val = load_dataset(
        DATA_DIR / "validation.npz"
    )

    X_test, y_test = load_dataset(
        DATA_DIR / "test.npz"
    )

    client_rows = []
    summary_rows = []
    reports = []

    def collect(result):

        clients, summaries, report = result

        client_rows.extend(clients)
        summary_rows.extend(summaries)
        reports.append(report)

    if args.mode == "matrix":

        checkpoints = discover_appfl_checkpoints()

        for i, (path, config) in enumerate(checkpoints):

            print(
                f"\nExperiment {i + 1}/{len(checkpoints)}"
            )

            partition = load_test_partition(
                config["clients"],
                config["alpha"],
                y_test,
            )

            collect(
                evaluate_checkpoint(
                    path,
                    "APP-FL",
                    config,
                    partition,
                    X_val,
                    y_val,
                    X_test,
                    y_test,
                    dp_compatible=True,
                    batch_size=args.batch_size,
                )
            )

    else:

        config = {
            "clients": args.clients,
            "alpha": args.alpha,
        }

        partition = load_test_partition(
            args.clients,
            args.alpha,
            y_test,
        )

        if args.mode == "single":

            if not args.checkpoint:
                parser.error("--checkpoint is required.")

            parsed = parse_appfl_filename(
                args.checkpoint
            )
            
            print("\n========== CHECKPOINT DEBUG ==========")

            print("Checkpoint:", args.checkpoint.name)
            print("Parsed configuration:", parsed)

            print(
                "Argument clients:",
                args.clients,
                type(args.clients)
            )

            print(
                "Argument alpha:",
                args.alpha,
                type(args.alpha)
            )

            if parsed is not None:

                print(
                    "Parsed clients:",
                    parsed["clients"],
                    type(parsed["clients"])
                )

                print(
                    "Parsed alpha:",
                    parsed["alpha"],
                    type(parsed["alpha"])
                )

                print(
                    "Clients match:",
                    parsed["clients"] == args.clients
                )

                print(
                    "Alpha matches:",
                    parsed["alpha"] == args.alpha
                )

            print("======================================\n")

            if parsed:

                if (
                    parsed["clients"] != args.clients
                    or parsed["alpha"] != args.alpha
                ):
                    raise ValueError(
                        "Checkpoint and partition mismatch."
                    )

                config.update(parsed)

            collect(
                evaluate_checkpoint(
                    args.checkpoint,
                    args.model_name or args.checkpoint.stem,
                    config,
                    partition,
                    X_val,
                    y_val,
                    X_test,
                    y_test,
                    args.dp_compatible or parsed is not None,
                    args.batch_size,
                )
            )

        elif args.mode == "cached":

            if not args.model_name:
                parser.error("--model-name is required.")

            directory = (
                ROOT / "results" / "evaluation"
                / args.model_name
            )

            report = json.loads(
                (directory / "report.json").read_text()
            )

            checkpoint = Path(report["checkpoint"])

            parsed = parse_appfl_filename(checkpoint)

            if parsed:

                if (
                    parsed["clients"] != args.clients
                    or parsed["alpha"] != args.alpha
                ):
                    raise ValueError(
                        "Cached checkpoint and partition mismatch."
                    )

                config.update(parsed)

            with np.load(
                directory / "predictions.npz",
                allow_pickle=False,
            ) as data:

                if not np.array_equal(
                    data["y_validation"], y_val
                ):
                    raise ValueError(
                        "Cached validation labels differ."
                    )

                if not np.array_equal(
                    data["y_test"], y_test
                ):
                    raise ValueError(
                        "Cached test labels differ."
                    )

                collect(
                    evaluate_scores(
                        args.model_name,
                        checkpoint,
                        config,
                        partition,
                        y_val,
                        data["validation_scores"],
                        y_test,
                        data["test_scores"],
                        threshold=report["selected_threshold"],
                        threshold_policy=report["threshold_policy"],
                    )
                )

        elif args.mode == "baselines":

            if not args.baseline_manifest:
                parser.error(
                    "--baseline-manifest is required."
                )

            manifest = json.loads(
                args.baseline_manifest.read_text()
            )

            for entry in manifest:

                if entry["scope"] == "federated":

                    if (
                        entry["clients"] != args.clients
                        or entry["alpha"] != args.alpha
                        or entry["partition_source_sha256"]
                        != partition["source_sha256"]
                    ):
                        raise ValueError(
                            f"Incompatible baseline: {entry['model']}"
                        )

                elif entry["scope"] != "centralized":
                    raise ValueError("Unknown model scope.")

                collect(
                    evaluate_checkpoint(
                        MODEL_DIR / entry["checkpoint"],
                        entry["model"],
                        {
                            **config,
                            "seed": entry.get("seed"),
                        },
                        partition,
                        X_val,
                        y_val,
                        X_test,
                        y_test,
                        entry.get("dp_compatible", False),
                        args.batch_size,
                    )
                )

    save_results(
        args.output_name,
        client_rows,
        summary_rows,
        reports,
    )


if __name__ == "__main__":
    main()