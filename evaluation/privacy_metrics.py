# evaluation/privacy_metrics.py

import math

import numpy as np

from opacus.accountants import RDPAccountant

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    average_precision_score,
    roc_auc_score,
    roc_curve,
)


def calculate_epsilon(history, delta):

    if not 0 < delta < 1:
        raise ValueError("Delta must be between 0 and 1.")

    accountant = RDPAccountant()

    total_steps = 0

    for event in history:

        sigma = float(event["noise_multiplier"])
        q = float(event["sample_rate"])
        steps = int(event["steps"])

        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("Invalid noise multiplier.")

        if not 0 < q <= 1:
            raise ValueError("Invalid sampling probability.")

        if steps < 0:
            raise ValueError("Invalid optimization steps.")

        for _ in range(steps):

            accountant.step(
                noise_multiplier=sigma,
                sample_rate=q,
            )

        total_steps += steps

    if total_steps == 0:
        return 0.0

    epsilon = accountant.get_epsilon(
        delta=delta
    )

    return float(epsilon)


def calculate_privacy_trajectory(history, delta):

    accountant = RDPAccountant()

    results = []
    total_steps = 0

    for event in history:

        sigma = float(event["noise_multiplier"])
        q = float(event["sample_rate"])
        steps = int(event["steps"])

        if sigma <= 0 or not math.isfinite(sigma):
            raise ValueError("Invalid noise multiplier.")

        if not 0 < q <= 1 or steps < 0:
            raise ValueError("Invalid accounting event.")

        for _ in range(steps):

            accountant.step(
                noise_multiplier=sigma,
                sample_rate=q,
            )

        total_steps += steps

        epsilon = (
            accountant.get_epsilon(delta=delta)
            if total_steps > 0
            else 0.0
        )

        results.append({
            "round": int(event["round"]),
            "noise_multiplier": sigma,
            "sample_rate": q,
            "round_steps": steps,
            "cumulative_steps": total_steps,
            "epsilon": float(epsilon),
            "delta": float(delta),
        })

    return results


def summarize_client_privacy(client_results):

    if not client_results:
        raise ValueError("No client privacy records.")

    values = np.asarray([
        row["epsilon"]
        for row in client_results
    ], dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Invalid epsilon values.")

    worst_index = int(np.argmax(values))

    return {
        "num_clients": len(values),
        "mean_epsilon": float(values.mean()),
        "median_epsilon": float(np.median(values)),
        "std_epsilon": float(values.std()),
        "min_epsilon": float(values.min()),
        "max_epsilon": float(values.max()),
        "epsilon_gap": float(
            values.max() - values.min()
        ),
        "worst_privacy_client": client_results[
            worst_index
        ]["client_id"],
    }


def binary_cross_entropy_scores(y_true, y_prob):

    y_true = np.asarray(y_true).reshape(-1)
    y_prob = np.asarray(
        y_prob, dtype=np.float64
    ).reshape(-1)

    if len(y_true) != len(y_prob):
        raise ValueError("Prediction length mismatch.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must be binary.")

    if not np.isfinite(y_prob).all():
        raise ValueError("Invalid probabilities.")

    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("Probabilities outside [0, 1].")

    y_prob = np.clip(
        y_prob,
        1e-7,
        1 - 1e-7,
    )

    return -(
        y_true * np.log(y_prob)
        + (1 - y_true) * np.log(1 - y_prob)
    )


def membership_attack_scores(
    y_true,
    y_prob,
    method="loss",
):

    losses = binary_cross_entropy_scores(
        y_true,
        y_prob,
    )

    y_true = np.asarray(y_true).reshape(-1)
    y_prob = np.asarray(y_prob).reshape(-1)

    if method == "loss":

        return -losses

    if method == "true_class_confidence":

        return np.where(
            y_true == 1,
            y_prob,
            1 - y_prob,
        )

    if method == "confidence":

        return np.maximum(
            y_prob,
            1 - y_prob,
        )

    if method == "entropy":

        p = np.clip(
            y_prob.astype(np.float64),
            1e-7,
            1 - 1e-7,
        )

        entropy = -(
            p * np.log(p)
            + (1 - p) * np.log(1 - p)
        )

        return -entropy

    raise ValueError(
        f"Unknown attack method: {method}"
    )


def select_attack_threshold(
    membership_labels,
    scores,
):

    fpr, tpr, thresholds = roc_curve(
        membership_labels,
        scores,
        drop_intermediate=False,
    )

    advantage = tpr - fpr

    best_index = int(np.argmax(advantage))

    return float(thresholds[best_index])


def evaluate_membership_attack(
    membership_labels,
    scores,
    threshold,
):

    labels = np.asarray(
        membership_labels
    ).reshape(-1)

    scores = np.asarray(
        scores
    ).reshape(-1)

    if len(labels) != len(scores):
        raise ValueError("Attack score length mismatch.")

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(
            "Attack requires members and non-members."
        )

    if not np.isfinite(scores).all():
        raise ValueError("Invalid attack scores.")

    predictions = (
        scores >= threshold
    ).astype(int)

    tpr = float(
        predictions[labels == 1].mean()
    )

    fpr = float(
        predictions[labels == 0].mean()
    )

    roc_fpr, roc_tpr, _ = roc_curve(
        labels,
        scores,
    )

    return {
        "num_samples": int(len(labels)),
        "num_members": int((labels == 1).sum()),
        "num_non_members": int((labels == 0).sum()),
        "attack_roc_auc": float(
            roc_auc_score(labels, scores)
        ),
        "attack_average_precision": float(
            average_precision_score(labels, scores)
        ),
        "attack_accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "attack_balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                predictions,
            )
        ),
        "attack_tpr": tpr,
        "attack_fpr": fpr,
        "attack_advantage": tpr - fpr,
        "threshold": (
            float(threshold)
            if np.isfinite(threshold)
            else None
        ),
        "tpr_at_fpr_001": float(
            np.max(roc_tpr[roc_fpr <= 0.01])
        ),
        "tpr_at_fpr_01": float(
            np.max(roc_tpr[roc_fpr <= 0.10])
        ),
    }