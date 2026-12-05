import numpy as np

from evaluation.detection_metrics import (
    evaluate_detection,
    validate_predictions,
)


METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "average_precision",
    "roc_auc",
    "mcc",
    "specificity",
    "false_positive_rate",
    "false_negative_rate",
]

LOWER_IS_BETTER = {
    "false_positive_rate",
    "false_negative_rate",
}


def select_max_f1_threshold(y_true, scores):

    y_true, scores = validate_predictions(
        y_true, scores
    )

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            "Validation requires both classes."
        )

    order = np.argsort(-scores, kind="stable")

    scores = scores[order]
    labels = y_true[order]

    # Last index for every distinct score.

    ends = np.r_[
        np.flatnonzero(scores[:-1] != scores[1:]),
        len(scores) - 1,
    ]

    tp = np.cumsum(labels)[ends]
    fp = ends + 1 - tp
    fn = labels.sum() - tp

    f1 = 2 * tp / (2 * tp + fp + fn)

    # Scores are descending, so argmax
    # favors the highest threshold on ties.

    return float(scores[ends[np.argmax(f1)]])


def compute_client_metrics(
    client_id,
    y_true,
    y_prob,
    threshold=0.5,
):

    y_true = np.asarray(y_true).reshape(-1)
    y_prob = np.asarray(y_prob).reshape(-1)

    if len(y_true) != len(y_prob):
        raise ValueError("Prediction length mismatch.")

    if len(y_true) == 0:

        return {
            "client_id": str(client_id),
            "n_samples": 0,
            "n_positive": 0,
            "n_negative": 0,
            "threshold": float(threshold),
            "theft_prevalence": None,
            "has_both_classes": False,
            "status": "empty",
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            **{metric: None for metric in METRICS},
        }

    metrics = evaluate_detection(
        y_true,
        y_prob,
        threshold,
    )

    cm = metrics.pop("confusion_matrix")

    n_positive = metrics["theft_count"]
    n_negative = metrics["normal_count"]

    both_classes = (
        n_positive > 0 and n_negative > 0
    )

    metrics.update({
        "client_id": str(client_id),
        "n_samples": metrics["num_samples"],
        "n_positive": n_positive,
        "n_negative": n_negative,
        "has_both_classes": both_classes,
        "status": "ok",
        "false_negative_rate": (
            cm["fn"] / n_positive
            if n_positive > 0
            else None
        ),
        **cm,
    })

    # Undefined metrics should not bias
    # client-level fairness aggregates.

    if n_positive == 0:

        metrics["recall"] = None
        metrics["f1"] = None

    if cm["tp"] + cm["fp"] == 0:
        metrics["precision"] = None

    if not both_classes:
        metrics["mcc"] = None

    return metrics


def jains_fairness_index(values):

    values = np.asarray(values, dtype=float)

    if len(values) == 0 or np.any(values < 0):
        return None

    denominator = len(values) * np.sum(values ** 2)

    if denominator == 0:
        return None

    return float(values.sum() ** 2 / denominator)


def summarize_client_metric(
    client_results,
    metric,
    higher_is_better=True,
):

    valid = [
        row for row in client_results
        if row.get(metric) is not None
        and np.isfinite(row[metric])
    ]

    result = {
        "metric": metric,
        "n_clients": len(client_results),
        "n_valid_clients": len(valid),
        "n_excluded_clients": (
            len(client_results) - len(valid)
        ),
    }

    if not valid:

        result.update({
            "macro_mean": None,
            "weighted_mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "worst_client_value": None,
            "worst_client_id": None,
            "best_client_value": None,
            "best_client_id": None,
            "fairness_gap": None,
            "jains_fairness_index": None,
        })

        return result

    values = np.array(
        [row[metric] for row in valid],
        dtype=float,
    )

    weights = np.array(
        [row["n_samples"] for row in valid],
        dtype=float,
    )

    worst = (
        np.argmin(values)
        if higher_is_better
        else np.argmax(values)
    )

    best = (
        np.argmax(values)
        if higher_is_better
        else np.argmin(values)
    )

    result.update({
        "macro_mean": float(values.mean()),
        "weighted_mean": float(
            np.average(values, weights=weights)
        ),
        "median": float(np.median(values)),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
        "worst_client_value": float(values[worst]),
        "worst_client_id": valid[worst]["client_id"],
        "best_client_value": float(values[best]),
        "best_client_id": valid[best]["client_id"],
        "fairness_gap": float(
            values.max() - values.min()
        ),
        "jains_fairness_index": (
            jains_fairness_index(values)
            if higher_is_better and metric != "mcc"
            else None
        ),
    })

    return result


def summarize_all_clients(client_results):

    return {
        metric: summarize_client_metric(
            client_results,
            metric,
            higher_is_better=(
                metric not in LOWER_IS_BETTER
            ),
        )
        for metric in METRICS
    }