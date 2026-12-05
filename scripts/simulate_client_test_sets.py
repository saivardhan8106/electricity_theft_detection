import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
PARTITION_DIR = ROOT / "data" / "client_partitions"
OUTPUT_DIR = ROOT / "data" / "client_test_partitions"


def load_split(split):

    with np.load(
        DATA_DIR / f"{split}.npz",
        allow_pickle=False,
    ) as data:

        y = data["y"].reshape(-1)
        ids = data["consumer_ids"].reshape(-1)

    if len(y) != len(ids):
        raise ValueError(f"Invalid {split} dataset.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"Invalid labels in {split}.")

    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate consumers in {split}.")

    return y, ids


def verify_split_independence():

    train_y, train_ids = load_split("train")
    val_y, val_ids = load_split("validation")
    test_y, test_ids = load_split("test")

    splits = {
        "train": set(train_ids),
        "validation": set(val_ids),
        "test": set(test_ids),
    }

    for a, b in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:

        overlap = splits[a] & splits[b]

        if overlap:
            raise ValueError(
                f"Data leakage: {a} and {b} "
                f"share {len(overlap)} consumers."
            )

    print("Consumer independence verified.")

    return train_y, test_y, test_ids


def allocate_counts(total, weights):

    weights = np.asarray(weights, dtype=float)

    if total == 0:
        return np.zeros(len(weights), dtype=int)

    if weights.sum() <= 0:
        raise ValueError(
            "Cannot allocate a class with zero training support."
        )

    expected = total * weights / weights.sum()

    counts = np.floor(expected).astype(int)

    remaining = total - counts.sum()

    order = np.argsort(
        -(expected - counts),
        kind="stable",
    )

    counts[order[:remaining]] += 1

    assert counts.sum() == total

    return counts


def create_test_partition(
    partition_path,
    train_y,
    test_y,
    test_ids,
    seed,
):

    with partition_path.open() as file:
        source = json.load(file)

    clients = source["clients"]

    num_clients = source["num_clients"]

    if len(clients) != num_clients:
        raise ValueError("Client count mismatch.")

    if len({c["client_id"] for c in clients}) != num_clients:
        raise ValueError("Duplicate client IDs.")

    if source["num_training_samples"] != len(train_y):
        raise ValueError("Training dataset size mismatch.")

    rng = np.random.default_rng(seed)

    train_counts = np.zeros(
        (num_clients, 2),
        dtype=int,
    )

    assignments = [[] for _ in clients]
    all_train_indices = []

    for i, client in enumerate(clients):

        client_id = client["client_id"]

        indices = np.asarray(
            client["train_indices"],
            dtype=int,
        )

        # Validate training indices.
        if indices.ndim != 1:
            raise ValueError(
                f"Invalid index dimensions: {client_id}"
            )

        if np.any(indices < 0) or np.any(
            indices >= len(train_y)
        ):
            raise ValueError(
                f"Invalid training indices: {client_id}"
            )

        # Validate recorded sample count.
        if len(indices) != client["num_samples"]:
            raise ValueError(
                f"Client sample count mismatch: {client_id}"
            )

        all_train_indices.extend(indices.tolist())

        # Calculate actual class counts from training labels.
        counts = np.bincount(
            train_y[indices],
            minlength=2,
        )

        # Safely retrieve recorded class counts.
        class_counts = client["class_counts"]

        recorded = np.array([
            int(class_counts.get("0", 0)),
            int(class_counts.get("1", 0)),
        ], dtype=int)

        # Validate recorded class counts.
        if not np.array_equal(counts, recorded):
            raise ValueError(
                f"Class counts mismatch in "
                f"{partition_path.name}, "
                f"client={client_id}. "
                f"Actual={counts.tolist()}, "
                f"Recorded={recorded.tolist()}"
            )

        # Identify single-class clients.
        if counts[0] == 0 or counts[1] == 0:

            print(
                f"[WARNING] Single-class or empty client: "
                f"{client_id} | "
                f"Partition: {partition_path.name} | "
                f"Normal: {counts[0]} | "
                f"Theft: {counts[1]}"
            )

        train_counts[i] = counts

    if not np.array_equal(
        np.sort(all_train_indices),
        np.arange(len(train_y)),
    ):
        raise ValueError(
            "Training partition is not exhaustive and disjoint."
        )

    # Allocate each class independently.

    for label in [0, 1]:

        indices = np.flatnonzero(test_y == label)

        rng.shuffle(indices)

        counts = allocate_counts(
            len(indices),
            train_counts[:, label],
        )

        start = 0

        for i, count in enumerate(counts):

            end = start + count

            assignments[i].extend(
                indices[start:end].tolist()
            )

            start = end

    output_clients = []

    for i, client in enumerate(clients):

        indices = np.asarray(
            assignments[i],
            dtype=int,
        )

        rng.shuffle(indices)

        counts = np.bincount(
            test_y[indices],
            minlength=2,
        )

        output_clients.append({
            "client_id": client["client_id"],
            "test_indices": indices.tolist(),
            "num_samples": int(len(indices)),
            "class_counts": {
                "0": int(counts[0]),
                "1": int(counts[1]),
            },
            "theft_prevalence": (
                float(counts[1] / len(indices))
                if len(indices)
                else None
            ),
        })

    all_indices = [
        index
        for client in output_clients
        for index in client["test_indices"]
    ]

    if not np.array_equal(
        np.sort(all_indices),
        np.arange(len(test_y)),
    ):
        raise ValueError(
            "Test partition is not exhaustive and disjoint."
        )

    result = {
        "description": (
            "Synthetic distribution-matched "
            "held-out client test partition"
        ),
        "partition_method": "training_class_share",
        "source_partition": partition_path.name,
        "source_sha256": hashlib.sha256(
            partition_path.read_bytes()
        ).hexdigest(),
        "test_dataset_sha256": hashlib.sha256(
            (DATA_DIR / "test.npz").read_bytes()
        ).hexdigest(),
        "num_clients": num_clients,
        "alpha": source["alpha"],
        "training_partition_seed": source["seed"],
        "test_partition_seed": seed,
        "num_test_samples": len(test_y),
        "clients": output_clients,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / partition_path.name

    if output_path.exists():

        existing = json.loads(output_path.read_text())

        if existing != result:
            raise FileExistsError(
                f"Different partition already exists: {output_path}"
            )

    else:

        output_path.write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )

    print(f"\nSaved: {output_path.name}")

    for client in output_clients:

        print(
            client["client_id"],
            "samples:", client["num_samples"],
            "normal:", client["class_counts"]["0"],
            "theft:", client["class_counts"]["1"],
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    train_y, test_y, test_ids = (
        verify_split_independence()
    )

    partitions = sorted(
        PARTITION_DIR.glob("clients_*_alpha_*.json")
    )

    if not partitions:
        raise FileNotFoundError("No training partitions found.")

    for path in partitions:

        create_test_partition(
            path,
            train_y,
            test_y,
            test_ids,
            args.seed,
        )


if __name__ == "__main__":
    main()