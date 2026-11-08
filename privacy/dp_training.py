
"""
Reusable Opacus DP-SGD utilities for APP-FL.

Privacy unit: one consumer's complete time series.

The PrivacyEngine must remain associated with the
client's training process across all federated rounds.
"""

import torch
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from opacus.utils.batch_memory_manager import BatchMemoryManager


def prepare_dp_model(model):
    """
    Convert unsupported layers and validate compatibility.

    Must be called before optimizer creation.
    """
    model = ModuleValidator.fix(model)
    ModuleValidator.validate(model, strict=True)
    return model


def make_private_client(
    model,
    data_loader,
    learning_rate=0.001,
    noise_multiplier=1.2,
    max_grad_norm=1.0,
    accountant="rdp",
    secure_mode=False,
):
    """
    Wrap model, optimizer, and loader for DP-SGD.

    Returns:
        private_model
        private_optimizer
        private_loader
        privacy_engine
    """
    if noise_multiplier <= 0:
        raise ValueError("Noise multiplier must be positive.")

    if max_grad_norm <= 0:
        raise ValueError("Clipping norm must be positive.")

    model = prepare_dp_model(model)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    privacy_engine = PrivacyEngine(
        accountant=accountant,
        secure_mode=secure_mode,
    )

    private_model, private_optimizer, private_loader = (
        privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            poisson_sampling=True,
        )
    )

    return (
        private_model,
        private_optimizer,
        private_loader,
        privacy_engine,
    )


def train_private_epochs(
    model,
    optimizer,
    data_loader,
    criterion,
    epochs=1,
    device="cpu",
    max_physical_batch_size=8,
    global_parameters=None,
    mu=0.0,
):
    """
    DP-SGD local training.

    Optionally adds a FedProx proximal term.

    The FedProx reference is fixed and data-independent
    within the round.

    Returns mean classification loss for diagnostics.
    """
    if mu < 0:
        raise ValueError("mu must be non-negative.")

    if mu > 0 and global_parameters is None:
        raise ValueError(
            "FedProx requires a global parameter snapshot."
        )

    model.train()
    total_loss = 0.0
    total_samples = 0

    with BatchMemoryManager(
        data_loader=data_loader,
        max_physical_batch_size=max_physical_batch_size,
        optimizer=optimizer,
    ) as memory_safe_loader:

        for _ in range(epochs):
            for X, y in memory_safe_loader:
                X = X.to(device)
                y = y.to(device)

                # Poisson sampling can produce empty batches.
                if len(y) == 0:
                    # Still execute the DP optimizer step so
                    # the sampled step is accounted for.
                    optimizer.zero_grad(set_to_none=True)
                    empty_loss = model(X).sum() * 0.0
                    empty_loss.backward()
                    optimizer.step()
                    continue

                optimizer.zero_grad(set_to_none=True)

                logits = model(X)
                classification_loss = criterion(logits, y)

                # For the initial DP baseline, mu should be 0.
                # See the FedProx integration notes below.
                if mu != 0:
                    raise NotImplementedError(
                        "Use the DP-compatible FedProx "
                        "gradient implementation described "
                        "in the integration section."
                    )

                classification_loss.backward()
                optimizer.step()

                total_loss += (
                    classification_loss.item() * len(y)
                )
                total_samples += len(y)

    return total_loss / max(total_samples, 1)


def privacy_report(
    privacy_engine,
    delta,
    client_id,
):
    """Return the cumulative privacy budget."""
    epsilon = privacy_engine.get_epsilon(delta)

    return {
        "client_id": client_id,
        "epsilon": float(epsilon),
        "delta": float(delta),
        "accountant": privacy_engine.accountant.mechanism(),
    }
