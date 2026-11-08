#!/usr/bin/env python3

"""
Create feature-distribution non-IID client partitions.

Consumers are clustered by summary statistics of their daily consumption sequences. 
Each cluster is assigned to a different client.

Input:
    data/processed/train.npz

Output:
    data/client_partitions/feature_skew_clients_<N>.json
    results/metrics/feature_skew_summary.json
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


TRAIN_PATH = Path("data/processed/train.npz")
OUTPUT_DIR = Path("data/client_partitions")
SUMMARY_PATH = Path("results/metrics/feature_skew_summary.json")

DEFAULT_CLIENT_COUNTS = [5, 10, 20]
DEFAULT_SEED = 42


def load_training_data(path: Path):
    """Load and validate the training arrays."""

    if not path.exists():
        raise FileNotFoundError(
            f"Training file not found: {path}\n"
            "Run scripts/preprocess_sgcc.py first."
        )

    with np.load(path, allow_pickle=False) as data:
        if "X" not in data.files or "y" not in data.files:
            raise ValueError(
                f"{path} must contain arrays named X and y. "
                f"Found: {data.files}"
            )

        X = data["X"]
        y = data["y"].reshape(-1)

    if X.ndim != 2:
        raise ValueError(
            f"Expected X shape (consumers, days); got {X.shape}."
        )

    if len(X) != len(y):
        raise ValueError("X and y have different sample counts.")

    if len(y) == 0:
        raise ValueError("The training set is empty.")

    if not np.isfinite(X).all():
        raise ValueError(
            "X contains NaN or infinite values. "
            "Fix preprocessing before partitioning."
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary labels 0 and 1.")

    return X.astype(np.float64, copy=False), y.astype(np.int64)


def extract_consumer_features(X: np.ndarray) -> np.ndarray:
    """
    Build a small feature vector for each consumer.

    Features describe the shape and variability of the daily sequence.
    They are used only for partitioning, not as model inputs.
    """

    features = np.column_stack(
        [
            np.mean(X, axis=1),
            np.std(X, axis=1),
            np.median(X, axis=1),
            np.quantile(X, 0.10, axis=1),
            np.quantile(X, 0.90, axis=1),
            np.mean(np.abs(np.diff(X, axis=1)), axis=1),
        ]
    )

    if not np.isfinite(features).all():
        raise ValueError(
            "Non-finite values found in consumer summary features."
        )

    return features


def build_feature_skew_partition(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    seed: int,
):
    """Cluster consumers and assign each cluster to one client."""

    if num_clients < 2:
        raise ValueError("Use at least 2 clients.")

    if len(X) < num_clients:
        raise ValueError(
            f"Only {len(X)} consumers are available for "
            f"{num_clients} clients."
        )

    # Summaries capture differences between consumption sequences.
    features = extract_consumer_features(X)

    # Standardize the summaries so that features with larger numerical
    # ranges do not dominate the clustering.
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    # KMeans creates one consumption-pattern cluster per client.
    # n_init is specified for reproducibility across sklearn versions.
    kmeans = KMeans(
        n_clusters=num_clients,
        random_state=seed,
        n_init=10,
    )

    cluster_labels = kmeans.fit_predict(scaled_features)

    partitions = [
        np.flatnonzero(cluster_labels == client_id).astype(np.int64)
        for client_id in range(num_clients)
    ]

    if any(len(indices) == 0 for indices in partitions):
        raise RuntimeError(
            "KMeans created an empty cluster. "
            "Try fewer clients or inspect the training data."
        )

    # KMeans cluster IDs are arbitrary; shuffle sample order within each
    # client while keeping the partition itself unchanged.
    rng = np.random.default_rng(seed)
    for indices in partitions:
        rng.shuffle(indices)

    # Validate complete, unique coverage.
    combined = np.concatenate(partitions)

    if len(combined) != len(y):
        raise AssertionError("Some training samples were not assigned.")

    if len(np.unique(combined)) != len(combined):
        raise AssertionError("A sample was assigned to multiple clients.")

    if not np.array_equal(np.sort(combined), np.arange(len(y))):
        raise AssertionError("Invalid or missing training sample indices.")

    return partitions, cluster_labels, features


def class_counts(y: np.ndarray) -> dict:
    """Return counts for both classes, including classes with zero cases."""

    return {
        "0": int(np.sum(y == 0)),
        "1": int(np.sum(y == 1)),
    }


def run_configuration(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    seed: int,
):
    """Create and save one feature-skew configuration."""

    partitions, cluster_labels, features = build_feature_skew_partition(
        X=X,
        y=y,
        num_clients=num_clients,
        seed=seed,
    )

    clients = []
    for client_id, indices in enumerate(partitions):
        local_X = X[indices]
        local_y = y[indices]

        clients.append(
            {
                "client_id": f"client_{client_id:03d}",
                "train_indices": indices.tolist(),
                "num_samples": int(len(indices)),
                "class_counts": class_counts(local_y),
                "feature_summary": {
                    "mean_of_consumer_means": float(
                        np.mean(np.mean(local_X, axis=1))
                    ),
                    "mean_of_consumer_stds": float(
                        np.mean(np.std(local_X, axis=1))
                    ),
                },
            }
        )

    output = {
        "description": (
            "Feature-skew partition using KMeans clustering of consumer "
            "consumption-sequence summary statistics. Indices reference "
            "rows in data/processed/train.npz."
        ),
        "partition_method": "kmeans_feature_clustering",
        "num_clients": int(num_clients),
        "seed": int(seed),
        "num_training_samples": int(len(y)),
        "overall_class_counts": class_counts(y),
        "num_consumption_days": int(X.shape[1]),
        "feature_names": [
            "sequence_mean",
            "sequence_std",
            "sequence_median",
            "sequence_q10",
            "sequence_q90",
            "mean_absolute_daily_change",
        ],
        "clients": clients,
        "validation": {
            "all_samples_assigned_once": True,
            "no_empty_clients": True,
            "original_labels_unchanged": True,
        },
    }

    output_path = OUTPUT_DIR / f"feature_skew_clients_{num_clients}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"\nSaved: {output_path}")
    print(f"Clients: {num_clients} | seed: {seed}")

    for client in clients:
        counts = client["class_counts"]
        print(
            f"  {client['client_id']}: "
            f"samples={client['num_samples']:,}, "
            f"normal={counts['0']:,}, "
            f"theft={counts['1']:,}, "
            f"mean={client['feature_summary']['mean_of_consumer_means']:.4f}, "
            f"std={client['feature_summary']['mean_of_consumer_stds']:.4f}"
        )

    # Summarize the feature differences across clusters.
    feature_separation = []
    for client_id, indices in enumerate(partitions):
        feature_separation.append(
            {
                "client_id": f"client_{client_id:03d}",
                "cluster_size": int(len(indices)),
                "cluster_label": int(client_id),
                "summary_feature_means": np.mean(
                    features[indices], axis=0
                ).tolist(),
            }
        )

    return {
        "file": str(output_path),
        "num_clients": int(num_clients),
        "seed": int(seed),
        "num_training_samples": int(len(y)),
        "overall_class_counts": class_counts(y),
        "client_summaries": [
            {
                "client_id": c["client_id"],
                "num_samples": c["num_samples"],
                "class_counts": c["class_counts"],
                "feature_summary": c["feature_summary"],
            }
            for c in clients
        ],
        "cluster_feature_summaries": feature_separation,
        "validation": output["validation"],
    }


def main():
    global OUTPUT_DIR
    import argparse

    parser = argparse.ArgumentParser(
        description="Simulate feature-skew federated clients."
    )
    parser.add_argument(
        "--clients",
        type=int,
        nargs="+",
        default=DEFAULT_CLIENT_COUNTS,
        help="Client counts, e.g. --clients 5 10 20",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed.",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=TRAIN_PATH,
        help="Path to train.npz.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory for client partition JSON files.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=SUMMARY_PATH,
        help="Path to combined summary JSON.",
    )

    args = parser.parse_args()

    if any(n < 2 for n in args.clients):
        raise ValueError("Every client count must be at least 2.")

    X, y = load_training_data(args.train)

    # Keep output paths configurable for the current invocation.
    OUTPUT_DIR = args.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for num_clients in dict.fromkeys(args.clients):
        results.append(
            run_configuration(
                X=X,
                y=y,
                num_clients=num_clients,
                seed=args.seed + num_clients,
            )
        )

    summary = {
        "partition_method": "kmeans_feature_clustering",
        "training_file": str(args.train),
        "base_seed": int(args.seed),
        "note": (
            "Only training consumers are partitioned. Validation and test "
            "sets remain untouched. Cluster assignment creates feature "
            "heterogeneity, but does not guarantee a particular label ratio."
        ),
        "configurations": results,
    }

    with args.summary.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nFEATURE-SKEW SIMULATION COMPLETED")
    print(f"Summary saved to: {args.summary}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError, AssertionError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
