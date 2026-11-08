
"""
Persistent private federated client.

Keeps its Opacus accountant across communication rounds.
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.cnn_lstm import CNNLSTM
from privacy.dp_training import (
    make_private_client,
    train_private_epochs,
)


class PrivateFederatedClient:
    def __init__(
        self,
        client_id,
        X,
        y,
        batch_size=32,
        lr=0.001,
        noise_multiplier=1.2,
        max_grad_norm=1.0,
    ):
        self.client_id = client_id
        self.num_samples = len(y)

        dataset = TensorDataset(
            torch.as_tensor(X, dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32),
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
        )

        (
            self.model,
            self.optimizer,
            self.loader,
            self.privacy_engine,
        ) = make_private_client(
            model=CNNLSTM(),
            data_loader=loader,
            learning_rate=lr,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
        )

        self.criterion = nn.BCEWithLogitsLoss()

    def set_global_parameters(self, state):
        """
        Load global weights into the underlying model.

        Do not reset the privacy accountant.
        """
        self.model._module.load_state_dict(state)

        # Reset Adam moments for a controlled per-round
        # optimizer-state policy, matching the earlier
        # non-private FedAvg implementation.
        self.optimizer.original_optimizer.state.clear()

    def train_round(self, local_epochs=1):
        return train_private_epochs(
            model=self.model,
            optimizer=self.optimizer,
            data_loader=self.loader,
            criterion=self.criterion,
            epochs=local_epochs,
            max_physical_batch_size=8,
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
