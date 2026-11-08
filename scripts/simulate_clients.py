#!/usr/bin/env python3

"""
Simulate federated clients for electricity-theft detection.

Input:
    data/processed/train.npz

Expected NPZ keys:
    X             - shape (number_of_consumers, number_of_days)
    y             - shape (number_of_consumers,)
    consumer_ids  - optional, but recommended

Output:
    data/client_partitions/clients_<N>_alpha_<A>.json
    results/metrics/client_partition_summary.json

The JSON assignments contain indices relative to the order of samples
in train.npz. Raw consumption readings and consumer IDs are not exported
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np


# Project paths (run this script from the project root).
TRAIN_PATH = Path("data/processed/train.npz")
PARTITION_DIR = Path("data/client_partitions")
SUMMARY_PATH = Path("results/metrics/client_partition_summary.json")

DEFAULT_CLIENT_COUNTS = [5, 10, 20]
DEFAULT_ALPHAS = [0.1, 0.5, 1.0]
DEFAULT_SEED = 42
MAX_ATTEMPTS = 1000


# Load the Training Dataset
def load_training_data(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Training file not found: {path}\n"
            "Run scripts/preprocess_sgcc.py successfully first."
        )

    with np.load(path, allow_pickle=False) as data:
        required = {"X", "y"}
        missing = required.difference(data.files)

        if missing:
            raise ValueError(
                f"{path} is missing required arrays: {sorted(missing)}. "
                f"Available arrays: {data.files}"
            )

        X = data["X"]
        y = data["y"].reshape(-1)

        consumer_ids = (
            data["consumer_ids"].reshape(-1)
            if "consumer_ids" in data.files
            else None
        )

    if X.ndim != 2:
        raise ValueError(
            f"Expected X to be 2-dimensional (consumers, days); "
            f"received shape {X.shape}."
        )

    if len(X) == 0:
        raise ValueError("The training split contains no consumers.")

    if len(X) != len(y):
        raise ValueError(
            f"X/y length mismatch: {len(X)} samples but {len(y)} labels."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "X contains NaN or infinite values. "
            "Resolve preprocessing problems before partitioning."
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            f"Expected binary labels 0 and 1; found {np.unique(y).tolist()}."
        )

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Both classes (0 and 1) must be present in the training split."
        )

    if consumer_ids is not None:
        if len(consumer_ids) != len(y):
            raise ValueError(
                "consumer_ids length does not match the training labels."
            )

        if len(np.unique(consumer_ids)) != len(consumer_ids):
            raise ValueError(
                "Duplicate consumer IDs detected in train.npz. "
                "Resolve this before creating client partitions."
            )

    print(f"Loaded training data: {path}")
    print(f"Consumers: {len(y):,}")
    print(f"Features per consumer: {X.shape[1]:,}")
    print(f"Class counts: {class_counts(y)}")

    return X, y


# Returns class counts as JSON compatible integers
def class_counts(labels):
    labels = np.asarray(labels).reshape(-1)
    return {
        str(int(label)): int(np.sum(labels == label))
        for label in np.unique(labels)
    }


# Partition samples using Dirichlet Distribution
def make_dirichlet_partition(
    y: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
):
    """
    Each class is allocated independently. All samples are assigned exactly once. 
    Empty clients are avoided by retrying the partition.
    A client may legitimately receive zero samples from either class.
    """
    
    if num_clients < 2:
        raise ValueError("num_clients must be at least 2.")
    if alpha <= 0:
        raise ValueError("alpha must be greater than 0.")

    rng = np.random.default_rng(seed)
    all_indices = np.arange(len(y))

    # Retry if a highly skewed draw leaves an entire client empty
    for attempt in range(1, MAX_ATTEMPTS + 1):
        client_indices = [[] for _ in range(num_clients)]

        for label in np.unique(y):
            label_indices = all_indices[y == label].copy()
            rng.shuffle(label_indices)

            # Randomly distribute this class across clients
            proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=float))

            # Multinomial allocation preserves every sample in this class
            allocation_counts = rng.multinomial(len(label_indices), proportions)

            start = 0
            for client_id, count in enumerate(allocation_counts):
                end = start + int(count)
                if count > 0:
                    client_indices[client_id].extend(label_indices[start:end].tolist())
                start = end

        # Ensure each client has at least one sample
        if all(len(indices) > 0 for indices in client_indices):
            for indices in client_indices:
                rng.shuffle(indices)

            return [
                np.asarray(indices, dtype=np.int64)
                for indices in client_indices
            ]

    raise RuntimeError(
        f"Could not create {num_clients} non-empty clients after "
        f"{MAX_ATTEMPTS} attempts for alpha={alpha}. "
        "Try fewer clients or a larger alpha."
    )


# Data Integrity Verification Checks
def validate_partition(partitions: list[np.ndarray], y: np.ndarray, num_clients: int,):
    
    # Client Count and Non-Empty validation
    if len(partitions) != num_clients:
        raise AssertionError("Unexpected number of client partitions.")
    if any(len(indices) == 0 for indices in partitions):
        raise AssertionError("At least one client has no samples.")

    combined = np.concatenate(partitions)
    if len(combined) != len(y):
        raise AssertionError(
            f"Sample count mismatch: assigned {len(combined)}, "
            f"expected {len(y)}."
        )
    if len(np.unique(combined)) != len(combined):
        raise AssertionError("A sample was assigned to multiple clients.")
    if not np.array_equal(np.sort(combined), np.arange(len(y))):
        raise AssertionError("Some training samples are missing or invalid indices exist.")

    # Confirm that all class counts add up to the training set counts
    assigned_counts = {0: 0, 1: 0}

    for indices in partitions:
        labels, counts = np.unique(y[indices], return_counts=True)
        for label, count in zip(labels, counts):
            assigned_counts[int(label)] += int(count)

    expected_counts = {
        int(label): int(np.sum(y == label))
        for label in np.unique(y)
    }

    if assigned_counts != expected_counts:
        raise AssertionError(
            f"Class counts changed: expected {expected_counts}, "
            f"got {assigned_counts}."
        )


# Orchestration and Single Partitioning Configuration
def create_one_configuration(y: np.ndarray, num_clients: int, alpha: float, seed: int, output_dir: Path,):

    # Use a deterministic but different seed for each configuration.
    config_seed = seed + num_clients * 10_000 + round(alpha * 1_000)
    partitions = make_dirichlet_partition(
        y=y,
        num_clients=num_clients,
        alpha=alpha,
        seed=config_seed,
    )
    validate_partition(partitions, y, num_clients)

    clients = []
    for client_id, indices in enumerate(partitions):
        local_y = y[indices]

        clients.append(
            {
                "client_id": f"client_{client_id:03d}",
                "train_indices": indices.tolist(),
                "num_samples": int(len(indices)),
                "class_counts": class_counts(local_y),
            }
        )
    
    # JSON output structure for this configuration
    output = {
        "description": (
            "Dirichlet label-distribution partition of the training split. "
            "Indices refer to row positions in data/processed/train.npz"
        ),
        "partition_method": "dirichlet_by_label",
        "num_clients": int(num_clients),
        "alpha": float(alpha),
        "seed": int(config_seed),
        "num_training_samples": int(len(y)),
        "overall_class_counts": class_counts(y),
        "clients": clients,
    }

    alpha_text = f"{alpha:.1f}"
    output_path = output_dir / (
        f"clients_{num_clients}_alpha_{alpha_text}.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    sizes = [client["num_samples"] for client in clients]

    print(f"\nSaved: {output_path}")
    print(
        f"Clients: {num_clients} | alpha: {alpha} | "
        f"seed: {config_seed}"
    )
    print(
        f"Client sizes — min: {min(sizes):,}, "
        f"max: {max(sizes):,}, "
        f"mean: {np.mean(sizes):,.1f}"
    )

    for client in clients:
        counts = client["class_counts"]
        print(
            f"  {client['client_id']}: "
            f"samples={client['num_samples']:,}, "
            f"normal={counts.get('0', 0):,}, "
            f"theft={counts.get('1', 0):,}"
        )

    return {
        "file": str(output_path),
        "num_clients": int(num_clients),
        "alpha": float(alpha),
        "seed": int(config_seed),
        "num_training_samples": int(len(y)),
        "overall_class_counts": class_counts(y),
        "client_sizes": sizes,
        "client_summaries": [
            {
                "client_id": client["client_id"],
                "num_samples": client["num_samples"],
                "class_counts": client["class_counts"],
            }
            for client in clients
        ],
        "validation": {
            "all_samples_assigned_once": True,
            "no_empty_clients": True,
            "class_counts_preserved": True,
        },
    }


# Set up command-line argument parsing
def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate federated client partitions for SGCC data."
    )

    parser.add_argument(
        "--train",
        type=Path,
        default=TRAIN_PATH,
        help="Path to the preprocessed training NPZ file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PARTITION_DIR,
        help="Directory for client assignment JSON files.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=SUMMARY_PATH,
        help="Path for the combined partition summary JSON.",
    )
    parser.add_argument(
        "--clients",
        type=int,
        nargs="+",
        default=DEFAULT_CLIENT_COUNTS,
        help="Client counts to simulate, e.g. --clients 5 10 20.",
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=DEFAULT_ALPHAS,
        help="Dirichlet alpha values, e.g. --alphas 0.1 0.5 1.0.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Base random seed for reproducibility.",
    )

    return parser.parse_args()


# Main function to orchestrate the partitioning process
def main():
    args = parse_args()
    if any(count < 2 for count in args.clients):
        raise ValueError("Every client count must be at least 2.")
    if any(alpha <= 0 for alpha in args.alphas):
        raise ValueError("Every alpha must be greater than 0.")

    # Preserve order while removing duplicate settings
    client_counts = list(dict.fromkeys(args.clients))
    alphas = list(dict.fromkeys(args.alphas))

    X, y = load_training_data(args.train)

    # X is checked and loaded to verify the feature array; the partition
    # file stores row indices rather than copying the full consumption data, to save memory
    del X
    
    # Directory creation for output files
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    
    # Grid search over client counts and alpha values to create configurations
    summaries = []
    for num_clients in client_counts:
        for alpha in alphas:
            summaries.append(
                create_one_configuration(
                    y=y,
                    num_clients=num_clients,
                    alpha=alpha,
                    seed=args.seed,
                    output_dir=args.output_dir,
                )
            )

    summary = {
        "project": "APP-FL electricity theft detection",
        "training_file": str(args.train),
        "partition_method": "dirichlet_by_label",
        "base_seed": int(args.seed),
        "note": (
            "Client assignments reference row indices in train.npz. "
            "Validation and test samples are not partitioned or used."
        ),
        "configurations": summaries,
    }

    with args.summary.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 60)
    print("CLIENT SIMULATION COMPLETED SUCCESSFULLY")
    print(f"Configuration files: {args.output_dir}")
    print(f"Combined summary:    {args.summary}")
    print(f"Configurations:      {len(summaries)}")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError, AssertionError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
