
"""
Standardized binary detection metrics for APP-FL.

Positive class:
    FLAG = 1 (electricity theft)

Inputs:
    y_true: binary ground-truth labels
    scores: theft probabilities or ranking scores
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def validate_predictions(y_true, scores):
    y_true = np.asarray(y_true).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)

    if len(y_true) != len(scores):
        raise ValueError("Labels and scores differ in length.")

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinity.")

    if ((scores < 0) | (scores > 1)).any():
        raise ValueError(
            "Expected theft probabilities between 0 and 1."
        )

    return y_true.astype(int), scores


def evaluate_detection(
    y_true,
    scores,
    threshold=0.5,
):
    y_true, scores = validate_predictions(
        y_true, scores
    )

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    # Defined as zero when no positive predictions exist.
    precision = precision_score(
        y_true, predictions, zero_division=0
    )

    recall = recall_score(
        y_true, predictions, zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0 else None
    )

    fpr = (
        fp / (fp + tn)
        if fp + tn > 0 else None
    )

    has_both_classes = len(np.unique(y_true)) == 2

    ap = (
        float(average_precision_score(y_true, scores))
        if has_both_classes else None
    )

    roc_auc = (
        float(roc_auc_score(y_true, scores))
        if has_both_classes else None
    )

    return {
        "num_samples": int(len(y_true)),
        "normal_count": int((y_true == 0).sum()),
        "theft_count": int((y_true == 1).sum()),
        "theft_prevalence": float(y_true.mean()),
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": (
            float(balanced_accuracy_score(y_true, predictions))
            if has_both_classes else None
        ),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": specificity,
        "false_positive_rate": fpr,
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "mcc": float(
            matthews_corrcoef(y_true, predictions)
        ),
        "average_precision": ap,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def select_threshold(
    y_true,
    scores,
    policy="max_f1",
    max_fpr=0.05,
):
    """
    Select threshold using VALIDATION data only.

    max_f1:
        Highest F1; ties favor higher threshold.

    recall_at_fpr:
        Highest recall among thresholds satisfying
        the validation FPR constraint.
        Ties favor lower FPR, then higher threshold.
    """

    y_true, scores = validate_predictions(
        y_true, scores
    )

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            "Threshold selection requires both classes."
        )

    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be between 0 and 1.")

    # Includes a threshold above all observed scores
    # to represent predicting no positive cases.
    candidates = np.unique(
        np.concatenate([
            scores,
            [np.nextafter(1.0, 2.0)],
        ])
    )

    if policy == "max_f1":
        best = None

        for threshold in candidates:
            predictions = (scores >= threshold).astype(int)

            f1 = f1_score(
                y_true, predictions, zero_division=0
            )

            key = (f1, threshold)

            if best is None or key > best[0]:
                best = (key, threshold)

        return float(best[1])

    if policy == "recall_at_fpr":
        best = None

        for threshold in candidates:
            metrics = evaluate_detection(
                y_true, scores, threshold
            )

            if metrics["false_positive_rate"] > max_fpr:
                continue

            key = (
                metrics["recall"],
                -metrics["false_positive_rate"],
                threshold,
            )

            if best is None or key > best[0]:
                best = (key, threshold)

        return float(best[1])

    raise ValueError(f"Unknown policy: {policy}")


def get_curves(y_true, scores):
    """Return ROC and precision-recall curve coordinates."""
    y_true, scores = validate_predictions(
        y_true, scores
    )

    if len(np.unique(y_true)) != 2:
        raise ValueError("Both classes required for curves.")

    precision, recall, pr_thresholds = (
        precision_recall_curve(y_true, scores)
    )

    fpr, tpr, roc_thresholds = roc_curve(
        y_true, scores
    )

    return {
        "precision": precision,
        "recall": recall,
        "pr_thresholds": pr_thresholds,
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_thresholds,
    }
