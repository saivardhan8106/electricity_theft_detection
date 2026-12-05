# evaluation/membership_inference.py

import numpy as np

from evaluation.privacy_metrics import (
    membership_attack_scores,
    select_attack_threshold,
    evaluate_membership_attack,
)


def build_attack_indices(
    y_train,
    y_test,
    seed=42,
    calibration_fraction=0.3,
):

    if not 0 < calibration_fraction < 1:
        raise ValueError(
            "Invalid calibration fraction."
        )

    y_train = np.asarray(y_train).reshape(-1)
    y_test = np.asarray(y_test).reshape(-1)

    rng = np.random.default_rng(seed)

    train_calibration = []
    test_calibration = []

    train_evaluation = []
    test_evaluation = []

    for label in [0, 1]:

        members = np.flatnonzero(
            y_train == label
        )

        non_members = np.flatnonzero(
            y_test == label
        )

        n = min(
            len(members),
            len(non_members),
        )

        if n < 2:
            raise ValueError(
                f"Insufficient records for class {label}."
            )

        members = rng.choice(
            members,
            size=n,
            replace=False,
        )

        non_members = rng.choice(
            non_members,
            size=n,
            replace=False,
        )

        split = int(
            n * calibration_fraction
        )

        split = max(1, min(split, n - 1))

        train_calibration.extend(
            members[:split]
        )

        test_calibration.extend(
            non_members[:split]
        )

        train_evaluation.extend(
            members[split:]
        )

        test_evaluation.extend(
            non_members[split:]
        )

    result = {
        "train_calibration": np.asarray(
            train_calibration, dtype=int
        ),
        "test_calibration": np.asarray(
            test_calibration, dtype=int
        ),
        "train_evaluation": np.asarray(
            train_evaluation, dtype=int
        ),
        "test_evaluation": np.asarray(
            test_evaluation, dtype=int
        ),
    }

    for indices in result.values():
        rng.shuffle(indices)

    return result


def assemble_attack_dataset(
    y_train,
    train_scores,
    y_test,
    test_scores,
    train_indices,
    test_indices,
):

    labels = np.concatenate([
        y_train[train_indices],
        y_test[test_indices],
    ])

    probabilities = np.concatenate([
        train_scores[train_indices],
        test_scores[test_indices],
    ])

    membership = np.concatenate([
        np.ones(len(train_indices), dtype=int),
        np.zeros(len(test_indices), dtype=int),
    ])

    return labels, probabilities, membership


def run_membership_inference(
    y_train,
    train_scores,
    y_test,
    test_scores,
    seed=42,
):

    y_train = np.asarray(y_train).reshape(-1)
    y_test = np.asarray(y_test).reshape(-1)

    train_scores = np.asarray(
        train_scores
    ).reshape(-1)

    test_scores = np.asarray(
        test_scores
    ).reshape(-1)

    if len(y_train) != len(train_scores):
        raise ValueError(
            "Training prediction length mismatch."
        )

    if len(y_test) != len(test_scores):
        raise ValueError(
            "Test prediction length mismatch."
        )

    indices = build_attack_indices(
        y_train,
        y_test,
        seed=seed,
    )

    calibration = assemble_attack_dataset(
        y_train,
        train_scores,
        y_test,
        test_scores,
        indices["train_calibration"],
        indices["test_calibration"],
    )

    evaluation = assemble_attack_dataset(
        y_train,
        train_scores,
        y_test,
        test_scores,
        indices["train_evaluation"],
        indices["test_evaluation"],
    )

    results = []

    for method in [
        "loss",
        "true_class_confidence",
        "confidence",
        "entropy",
    ]:

        cal_y, cal_prob, cal_membership = (
            calibration
        )

        eval_y, eval_prob, eval_membership = (
            evaluation
        )

        calibration_scores = (
            membership_attack_scores(
                cal_y,
                cal_prob,
                method,
            )
        )

        threshold = select_attack_threshold(
            cal_membership,
            calibration_scores,
        )

        evaluation_scores = (
            membership_attack_scores(
                eval_y,
                eval_prob,
                method,
            )
        )

        metrics = evaluate_membership_attack(
            eval_membership,
            evaluation_scores,
            threshold,
        )

        results.append({
            "attack_method": method,
            "attack_seed": seed,
            "scope": "all",
            **metrics,
        })

        # Class-specific membership leakage.

        for label in [0, 1]:

            mask = eval_y == label

            class_metrics = (
                evaluate_membership_attack(
                    eval_membership[mask],
                    evaluation_scores[mask],
                    threshold,
                )
            )

            results.append({
                "attack_method": method,
                "attack_seed": seed,
                "scope": (
                    "normal"
                    if label == 0
                    else "theft"
                ),
                **class_metrics,
            })

    return results