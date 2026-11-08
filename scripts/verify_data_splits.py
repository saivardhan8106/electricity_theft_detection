from pathlib import Path
import numpy as np

DATA_DIR = Path("data/processed")

SPLITS = {
    "train": DATA_DIR / "train.npz",
    "validation": DATA_DIR / "validation.npz",
    "test": DATA_DIR / "test.npz",
}


def load_split(name, path):
    
    # File Verification and Loading
    if not path.exists():
        raise FileNotFoundError(
            f"{name} dataset not found: {path.resolve()}\n"
            "Run preprocessing first."
        )

    with np.load(path, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"]
        consumer_ids = data["consumer_ids"].astype(str)
        
    # Data Integration and Validation
    if len(X) != len(y) or len(y) != len(consumer_ids):
        raise ValueError(
            f"{name}: X, y, and consumer_ids have different lengths."
        )

    if len(y) == 0:
        raise ValueError(f"{name} split is empty.")

    if not np.isfinite(X).all():
        raise ValueError(
            f"{name} contains NaN or infinite feature values."
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            f"{name} contains labels other than 0 and 1."
        )

    if len(np.unique(consumer_ids)) != len(consumer_ids):
        raise ValueError(
            f"{name} contains duplicate consumer IDs."
        )

    return X, y, consumer_ids


def main():
    
    # Load the splits
    loaded = {
        name: load_split(name, path) for name, path in SPLITS.items()
    }
    
    # Log Statistics
    print("=== SPLIT VERIFICATION ===\n")

    all_ids = {}

    for name, (X, y, ids) in loaded.items():
        all_ids[name] = set(ids.tolist())
        unique, counts = np.unique(y, return_counts=True)
        label_counts = dict(zip(unique.tolist(), counts.tolist()))
        print(f"{name.upper()}")
        print("Consumers:", len(y))
        print("Feature shape:", X.shape)
        print("Class counts:", label_counts)
        print("Class 1 percentage:", f"{100 * y.mean():.2f}%")
        print()
    
    # Data Leakage/Overlap Check
    train_ids = all_ids["train"]
    val_ids = all_ids["validation"]
    test_ids = all_ids["test"]

    overlaps = {
        "train-validation": train_ids & val_ids,
        "train-test": train_ids & test_ids,
        "validation-test": val_ids & test_ids,
    }

    print("=== CONSUMER LEAKAGE CHECK ===")

    for comparison, shared_ids in overlaps.items():
        print(f"{comparison} overlap: {len(shared_ids)}")

    if any(overlaps.values()):
        raise ValueError(
            "Consumer leakage detected: the same consumer appears "
            "in multiple splits."
        )

    total = sum(len(ids) for ids in all_ids.values())
    print("\nTotal consumers across splits:", total)
    print("All checks passed: no consumer overlap detected.")


if __name__ == "__main__":
    main()
