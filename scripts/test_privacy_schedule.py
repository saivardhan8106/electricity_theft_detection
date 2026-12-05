import math

from evaluation.privacy_schedule import (
    derive_privacy_schedule,
    reconstruct_client_epsilon,
)


DELTA = 1.2041377439977695e-05

CASES = [
    {
        "name": "K10_alpha1.0_client001",
        "num_samples": 1670,
        "original_batches": 105,
        "private_batches": 104,
        "epsilon_r1": 0.75033020,
        "epsilon_r10": 1.40254471,
    },
    {
        "name": "K20_alpha0.5_client003",
        "num_samples": 1573,
        "original_batches": 99,
        "private_batches": 98,
        "epsilon_r1": 0.78097230,
        "epsilon_r10": 1.45116656,
    },
    {
        "name": "K5_alpha0.5_client000_control",
        "num_samples": 1348,
        "original_batches": 85,
        "private_batches": 85,
        "epsilon_r1": 0.81145538,
        "epsilon_r10": 1.57275223,
    },
]


def test_case(case):

    schedule = derive_privacy_schedule(
        num_samples=case["num_samples"],
        batch_size=16,
    )

    assert (
        schedule["original_batches"]
        == case["original_batches"]
    )

    assert (
        schedule["private_batches"]
        == case["private_batches"]
    )

    for rounds in (1, 10):

        result = reconstruct_client_epsilon(
            num_samples=case["num_samples"],
            batch_size=16,
            noise_multiplier=1.2,
            local_epochs=1,
            completed_rounds=rounds,
            delta=DELTA,
        )

        reconstructed = result[
            "reconstructed_epsilon"
        ]

        expected = case[f"epsilon_r{rounds}"]

        assert math.isclose(
            reconstructed,
            expected,
            rel_tol=1e-5,
            abs_tol=1e-5,
        ), (
            f"{case['name']} round {rounds}: "
            f"expected={expected}, "
            f"actual={reconstructed}"
        )

        print(
            f"PASS {case['name']} "
            f"round={rounds} "
            f"epsilon={reconstructed:.8f}"
        )


def main():

    for case in CASES:
        test_case(case)

    print(
        "\nAll privacy schedule tests passed."
    )


if __name__ == "__main__":
    main()