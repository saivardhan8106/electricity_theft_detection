
from pathlib import Path
import json
import time

import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
)


DATA_DIR = Path("data/processed")
MODEL_DIR = Path("results/models")
METRIC_DIR = Path("results/metrics")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def load_split(name):
    with np.load(DATA_DIR / f"{name}.npz", allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"]).reshape(-1).astype(int)

    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f"Invalid {name} split shapes.")

    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite features in {name}.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"Invalid labels in {name}.")

    return X, y


def select_threshold(y_true, scores):
    """
    Select a threshold maximizing validation F1.
    Never tune the threshold on test data.
    """
    thresholds = np.linspace(0.05, 0.95, 181)

    f1_values = [
        f1_score(y_true, scores >= t, zero_division=0)
        for t in thresholds
    ]

    return float(thresholds[int(np.argmax(f1_values))])


def evaluate(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "pr_auc_average_precision": float(
            average_precision_score(y_true, scores)
        ),
        "roc_auc": (
            float(roc_auc_score(y_true, scores))
            if len(np.unique(y_true)) == 2 else None
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(y_true, predictions)),
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0.0
        ),
        "threshold": threshold,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")
    X_test, y_test = load_split("test")

    if len(np.unique(y_train)) != 2:
        raise ValueError("Training data must contain both classes.")

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        ),
    }

    all_results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")

        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start

        val_scores = model.predict_proba(X_val)[:, 1]
        threshold = select_threshold(y_val, val_scores)

        test_scores = model.predict_proba(X_test)[:, 1]

        metrics = evaluate(y_test, test_scores, threshold)
        metrics["training_seconds"] = round(train_seconds, 2)
        metrics["model"] = name

        joblib.dump(model, MODEL_DIR / f"{name}.joblib")

        with (METRIC_DIR / f"{name}_test.json").open("w") as f:
            json.dump(metrics, f, indent=2)

        all_results[name] = metrics

        print(
            f"PR-AUC={metrics['pr_auc_average_precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}, "
            f"FPR={metrics['false_positive_rate']:.4f}"
        )

    with (METRIC_DIR / "centralized_ml_summary.json").open("w") as f:
        json.dump(all_results, f, indent=2)

    print("\nTraditional ML baselines completed.")


if __name__ == "__main__":
    main()
