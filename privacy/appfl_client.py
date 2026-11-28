
import torch


from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from opacus import PrivacyEngine
from opacus.validators import ModuleValidator

from models.cnn_lstm import CNNLSTM
from losses.class_balanced_focal import (
    ClassBalancedFocalLoss,
    compute_class_balanced_weights,
)


class APPFLClient:
    """
    Persistent DP-SGD federated client.

    - One consumer per training example
    - Opacus Poisson sampling
    - Public/fixed class-balanced focal weights
    - Plain SGD + FedProx correction
    - Persistent privacy accountant
    """

    def __init__(
        self,
        client_id,
        X,
        y,
        batch_size=32,
        learning_rate=0.001,
        noise_multiplier=1.2,
        max_grad_norm=1.0,
        beta=0.9999,
        gamma=2.0,
        public_class_counts=(950, 50),
    ):
        self.client_id = client_id
        self.num_samples = len(y)
        self.learning_rate = learning_rate

        if self.num_samples == 0:
            raise ValueError("Client dataset is empty.")

        if batch_size < 1:
            raise ValueError("Batch size must be positive.")

        if noise_multiplier <= 0 or max_grad_norm <= 0:
            raise ValueError("Invalid DP parameters.")

        if any(n <= 0 for n in public_class_counts):
            raise ValueError(
                "Public reference counts must be positive."
            )

        dataset = TensorDataset(
            torch.as_tensor(X, dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32),
        )

        loader = DataLoader(
            dataset,
            batch_size=min(batch_size, self.num_samples),
            shuffle=True,
            num_workers=0,
        )

        model = CNNLSTM()
        model = ModuleValidator.fix(model)
        ModuleValidator.validate(model, strict=True)

        # Plain SGD, without momentum or weight decay.
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.0,
            weight_decay=0.0,
        )

        self.privacy_engine = PrivacyEngine(
            accountant="rdp",
            secure_mode=False,
        )

        (
            self.model,
            self.optimizer,
            self.loader,
        ) = self.privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            poisson_sampling=True,
        )

        # These reference counts are PUBLIC assumptions.
        reference_labels = (
            [0] * public_class_counts[0]
            + [1] * public_class_counts[1]
        )

        weights = compute_class_balanced_weights(
            reference_labels,
            beta=beta,
        )

        self.criterion = ClassBalancedFocalLoss(
            class_weights=weights,
            gamma=gamma,
        )

        self.global_reference = None

    def set_global_parameters(self, global_state):
        """
        Broadcast global model to this client.

        The privacy accountant is NOT reset.
        """
        self.model._module.load_state_dict(
            global_state,
            strict=True,
        )

        self.global_reference = snapshot_parameters(
            self.model._module
        )

        # Plain SGD has no momentum state to preserve.
        self.optimizer.original_optimizer.state.clear()

    def train_round(self, local_epochs=1, mu=0.01):
        """
        Private local training with proximal correction.

        No BatchMemoryManager is used in this initial
        implementation: each sampled batch is processed
        as a single logical DP batch.
        """
        if self.global_reference is None:
            raise RuntimeError(
                "Set global parameters before training."
            )

        if local_epochs < 1:
            raise ValueError("local_epochs must be positive.")

        self.model.train()

        total_loss = 0.0
        total_samples = 0

        for _ in range(local_epochs):
            for X, y in self.loader:
                self.optimizer.zero_grad(set_to_none=True)

                is_empty = len(y) == 0

                if is_empty:
                    # A zero-gradient dummy sample represents
                    # an empty Poisson draw. It contributes
                    # no data-dependent gradient, but the
                    # private optimizer still performs a
                    # noisy, accounted step.
                    X = torch.zeros(
                        (1, X.shape[1]),
                        dtype=X.dtype,
                        device=X.device,
                    )
                    y = torch.zeros(
                        1,
                        dtype=y.dtype,
                        device=y.device,
                    )

                pre_step = snapshot_parameters(
                    self.model._module
                )

                logits = self.model(X)
                loss = self.criterion(logits, y)

                if is_empty:
                    loss = loss * 0.0

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite classification loss."
                    )

                loss.backward()

                # Opacus clips individual gradients, adds
                # noise, and performs the SGD update.
                self.optimizer.step()

                # Exact combined-gradient correction for
                # plain SGD without momentum/weight decay.
                apply_sgd_proximal_correction(
                    model=self.model._module,
                    pre_step_parameters=pre_step,
                    global_parameters=self.global_reference,
                    learning_rate=self.learning_rate,
                    mu=mu,
                )

                if not is_empty:
                    total_loss += loss.item() * len(y)
                    total_samples += len(y)

        return (
            total_loss / total_samples
            if total_samples else None
        )

    def get_parameters(self):
        return {
            name: value.detach().cpu().clone()
            for name, value in
            self.model._module.state_dict().items()
        }

    def get_epsilon(self, delta):
        return float(
            self.privacy_engine.get_epsilon(delta)
        )


@torch.no_grad()
def apply_sgd_proximal_correction(
    model,
    pre_step_parameters,
    global_parameters,
    learning_rate,
    mu,
):
    """
    Add FedProx's gradient contribution after a DP-SGD step.

    Valid for plain SGD without momentum or weight decay.

    pre_step_parameters:
        Parameter snapshot immediately BEFORE DP-SGD step.

    global_parameters:
        Frozen global model parameters from the
        beginning of the communication round.
    """

    if mu < 0:
        raise ValueError("mu must be non-negative.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if mu == 0:
        return

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if name not in pre_step_parameters:
            raise KeyError(f"Missing pre-step parameter: {name}")

        if name not in global_parameters:
            raise KeyError(f"Missing global parameter: {name}")

        pre_step = pre_step_parameters[name]
        global_reference = global_parameters[name]

        if (
            parameter.shape != pre_step.shape
            or parameter.shape != global_reference.shape
        ):
            raise ValueError(
                f"Parameter shape mismatch: {name}"
            )

        correction = (
            learning_rate
            * mu
            * (pre_step - global_reference)
        )

        parameter.sub_(correction)


def snapshot_parameters(model):
    """Copy trainable model parameters without gradients."""
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
