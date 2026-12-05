import math
import inspect

import torch
import opacus

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.utils.uniform_sampler import UniformWithReplacementSampler


BATCH_SIZE = 16
SIGMA = 1.2
CLIP = 1.0
DELTA = 1.2041377439977695e-05

CASES = [
    {
        "name": "K10_alpha1.0_client001",
        "num_samples": 1670,
        "logged_round_1": 0.75033020,
        "logged_round_10": 1.40254471,
    },
    {
        "name": "K20_alpha0.5_client003",
        "num_samples": 1573,
        "logged_round_1": 0.78097230,
        "logged_round_10": 1.45116656,
    },
    {
        "name": "K5_alpha0.5_client000_control",
        "num_samples": 1348,
        "logged_round_1": 0.81145538,
        "logged_round_10": 1.57275223,
    },
]


def calculate_epsilon(sample_rate, steps):
    accountant = RDPAccountant()

    accountant.history = [
        (SIGMA, sample_rate, steps)
    ]

    return float(
        accountant.get_epsilon(delta=DELTA)
    )


def inspect_case(case):

    n = case["num_samples"]

    print("\n" + "=" * 85)
    print(case["name"])
    print("=" * 85)

    # Synthetic dataset: no private SGCC records required.
    X = torch.zeros(n, 1)
    y = torch.zeros(n, 1)

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )

    model = nn.Linear(1, 1)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01,
    )

    engine = PrivacyEngine(
        accountant="rdp",
        secure_mode=False,
    )

    model, optimizer, private_loader = (
        engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            noise_multiplier=SIGMA,
            max_grad_norm=CLIP,
            poisson_sampling=True,
        )
    )

    original_batches = len(loader)
    private_batches = len(private_loader)

    original_q = 1.0 / original_batches
    private_q = 1.0 / private_batches

    sampler_q = getattr(
        private_loader.batch_sampler,
        "sample_rate",
        None,
    )

    print("Number of samples:", n)
    print("Original batches:", original_batches)
    print("Private batches:", private_batches)
    print("Original sample rate:", original_q)
    print("Private reciprocal rate:", private_q)
    print("Sampler sample rate:", sampler_q)
    print("Reciprocal:", 1.0 / original_q)
    print("Integer reciprocal:", int(1.0 / original_q))

    # Execute one synthetic optimizer step to inspect
    # the actual accountant hook's sampling probability.
    batch_X = torch.zeros(1, 1)
    batch_y = torch.zeros(1, 1)

    optimizer.zero_grad()

    predictions = model(batch_X)

    loss = nn.functional.mse_loss(
        predictions,
        batch_y,
    )

    loss.backward()
    optimizer.step()

    history = engine.accountant.history

    print("\nActual accountant history:", history)

    if not history:
        raise RuntimeError(
            "No optimizer step recorded by accountant."
        )

    actual_sigma, accountant_q, recorded_steps = history[-1]

    print("Accountant noise multiplier:", actual_sigma)
    print("Accountant sample rate:", accountant_q)
    print("Recorded diagnostic steps:", recorded_steps)

    candidates = {
        "Original reconstruction": (
            original_q,
            original_batches,
        ),
        "Original rate / private steps": (
            original_q,
            private_batches,
        ),
        "Private rate / original steps": (
            private_q,
            original_batches,
        ),
        "Private rate / private steps": (
            private_q,
            private_batches,
        ),
        "Actual hook rate / private steps": (
            accountant_q,
            private_batches,
        ),
    }

    print("\nCANDIDATE ACCOUNTING SCHEDULES")

    for name, (q, batches) in candidates.items():

        eps1 = calculate_epsilon(q, batches)
        eps10 = calculate_epsilon(q, batches * 10)

        match1 = math.isclose(
            eps1,
            case["logged_round_1"],
            rel_tol=1e-5,
            abs_tol=1e-5,
        )

        match10 = math.isclose(
            eps10,
            case["logged_round_10"],
            rel_tol=1e-5,
            abs_tol=1e-5,
        )

        print(f"\n{name}")
        print(f"  Sample rate: {q:.12f}")
        print(f"  Steps per round: {batches}")
        print(f"  Epsilon R1: {eps1:.8f}")
        print(f"  Epsilon R10: {eps10:.8f}")
        print(f"  Match R1: {match1}")
        print(f"  Match R10: {match10}")

        if match1 and match10:
            print("  RESULT: MATCHED BOTH ROUNDS")


def main():

    print("PyTorch version:", torch.__version__)
    print("Opacus version:", opacus.__version__)

    print("\nOPACUS SAMPLER IMPLEMENTATION")

    print(
        inspect.getsource(
            UniformWithReplacementSampler.__init__
        )
    )

    for case in CASES:
        inspect_case(case)


if __name__ == "__main__":
    main()