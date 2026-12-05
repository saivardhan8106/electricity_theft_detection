
"""
Reconstruct the effective Opacus privacy accounting schedule.

Validated environment:
    Opacus 1.6.0
    PyTorch 2.14.1

This module does not train models or access consumer records.
"""

import math
from functools import lru_cache

import torch
import opacus

from torch.utils.data import DataLoader, TensorDataset
from opacus.data_loader import DPDataLoader
from opacus.accountants import RDPAccountant


VALIDATED_OPACUS_VERSION = "1.6.0"


@lru_cache(maxsize=None)
def derive_privacy_schedule(
    num_samples: int,
    batch_size: int,
) -> dict:

    num_samples = int(num_samples)
    batch_size = int(batch_size)

    if num_samples <= 0:
        raise ValueError(
            "num_samples must be positive."
        )

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be positive."
        )

    if opacus.__version__ != VALIDATED_OPACUS_VERSION:
        raise RuntimeError(
            f"Installed Opacus version: {opacus.__version__}. "
            f"Validated version: {VALIDATED_OPACUS_VERSION}. "
            "Revalidate the accounting schedule before proceeding."
        )

    # Synthetic dataset compatible with Opacus DPDataLoader.
    # Each sample contains an input tensor and a label tensor.
    # No actual SGCC consumer records are accessed.

    dataset = TensorDataset(
        torch.zeros(
            (num_samples, 1),
            dtype=torch.float32,
        ),
        torch.zeros(
            num_samples,
            dtype=torch.int64,
        ),
    )

    original_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    original_batches = len(original_loader)

    # Reproduce the actual Opacus private DataLoader.
    private_loader = DPDataLoader.from_data_loader(
        original_loader,
        distributed=False,
    )

    private_batches = len(private_loader)

    if private_batches <= 0:
        raise RuntimeError(
            "Private DataLoader contains no batches."
        )

    sampler_rate = float(
        private_loader.batch_sampler.sample_rate
    )

    # Confirmed by the PrivacyEngine diagnostic
    # for Opacus 1.6.0.
    accountant_rate = 1.0 / private_batches

    if not 0 < sampler_rate <= 1:
        raise RuntimeError(
            f"Invalid sampler rate: {sampler_rate}"
        )

    if not 0 < accountant_rate <= 1:
        raise RuntimeError(
            f"Invalid accountant rate: {accountant_rate}"
        )

    return {
        "num_samples": num_samples,
        "batch_size": batch_size,
        "original_batches": original_batches,
        "private_batches": private_batches,
        "sampler_rate": sampler_rate,
        "accountant_rate": accountant_rate,
        "batch_count_difference": (
            original_batches - private_batches
        ),
        "opacus_version": opacus.__version__,
    }


def reconstruct_client_epsilon(
    num_samples: int,
    batch_size: int,
    noise_multiplier: float,
    local_epochs: int,
    completed_rounds: int,
    delta: float,
) -> dict:

    if (
        not math.isfinite(noise_multiplier)
        or noise_multiplier <= 0
    ):
        raise ValueError(
            "Noise multiplier must be finite and positive."
        )

    if not 0 < delta < 1:
        raise ValueError(
            "Delta must be between zero and one."
        )

    if local_epochs <= 0:
        raise ValueError(
            "Local epochs must be positive."
        )

    if completed_rounds < 0:
        raise ValueError(
            "Completed rounds cannot be negative."
        )

    schedule = derive_privacy_schedule(
        num_samples=num_samples,
        batch_size=batch_size,
    )

    steps_per_round = (
        schedule["private_batches"]
        * local_epochs
    )

    cumulative_steps = (
        steps_per_round
        * completed_rounds
    )

    if cumulative_steps == 0:

        epsilon = 0.0

    else:

        accountant = RDPAccountant()

        accountant.history = [
            (
                float(noise_multiplier),
                schedule["accountant_rate"],
                cumulative_steps,
            )
        ]

        epsilon = float(
            accountant.get_epsilon(delta=delta)
        )

    return {
        **schedule,
        "noise_multiplier": noise_multiplier,
        "local_epochs": local_epochs,
        "completed_rounds": completed_rounds,
        "steps_per_round": steps_per_round,
        "cumulative_steps": cumulative_steps,
        "delta": delta,
        "reconstructed_epsilon": epsilon,
    }
