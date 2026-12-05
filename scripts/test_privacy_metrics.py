import json

import numpy as np

from evaluation.privacy_metrics import (
    calculate_epsilon,
    calculate_privacy_trajectory,
    membership_attack_scores,
    select_attack_threshold,
    evaluate_membership_attack,
)


def test_privacy_accounting():

    delta = 1e-5

    history = [
        {
            "round": r,
            "noise_multiplier": 1.2,
            "sample_rate": 0.01,
            "steps": 100,
        }
        for r in range(1, 11)
    ]

    epsilon = calculate_epsilon(
        history,
        delta,
    )

    trajectory = calculate_privacy_trajectory(
        history,
        delta,
    )

    values = [
        row["epsilon"]
        for row in trajectory
    ]

    assert epsilon > 0

    assert all(
        b >= a - 1e-8
        for a, b in zip(
            values[:-1],
            values[1:],
        )
    )

    assert np.isclose(
        epsilon,
        values[-1],
    )

    print("\nPrivacy accounting test:")

    print(json.dumps({
        "epsilon": epsilon,
        "delta": delta,
        "total_steps": 1000,
        "status": "PASS",
    }, indent=2))


def test_noise_sensitivity():

    def epsilon_for_noise(sigma):

        return calculate_epsilon(
            [{
                "noise_multiplier": sigma,
                "sample_rate": 0.01,
                "steps": 1000,
            }],
            delta=1e-5,
        )

    low_noise = epsilon_for_noise(0.8)
    medium_noise = epsilon_for_noise(1.2)
    high_noise = epsilon_for_noise(2.0)

    assert low_noise > medium_noise > high_noise

    print("\nNoise sensitivity test:")

    print(json.dumps({
        "sigma_0.8": low_noise,
        "sigma_1.2": medium_noise,
        "sigma_2.0": high_noise,
        "status": "PASS",
    }, indent=2))


def test_membership_attack():

    # Synthetic calibration examples.

    calibration_labels = np.array([
        1, 1, 0, 0
    ])

    calibration_scores = np.array([
        -0.05, -0.1, -0.8, -1.0
    ])

    threshold = select_attack_threshold(
        calibration_labels,
        calibration_scores,
    )

    # Separate synthetic evaluation examples.

    y_true = np.array([
        1, 0, 1, 0
    ])

    y_prob = np.array([
        0.99, 0.01, 0.4, 0.6
    ])

    membership = np.array([
        1, 1, 0, 0
    ])

    scores = membership_attack_scores(
        y_true,
        y_prob,
        method="loss",
    )

    metrics = evaluate_membership_attack(
        membership,
        scores,
        threshold,
    )

    assert metrics["attack_roc_auc"] == 1.0
    assert metrics["attack_accuracy"] == 1.0

    print("\nMembership inference test:")

    print(json.dumps(
        metrics,
        indent=2,
        allow_nan=False,
    ))


def main():

    test_privacy_accounting()
    test_noise_sensitivity()
    test_membership_attack()

    print("\nAll privacy metrics tests passed.")


if __name__ == "__main__":
    main()