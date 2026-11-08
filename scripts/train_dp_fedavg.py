
"""
Minimal sequential DP-FedAvg simulation.

Uses five SGCC clients and persistent Opacus accountants.
Runs on CPU.

This is an experimental baseline, not a production
secure-aggregation deployment.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from models.cnn_lstm import CNNLSTM
from privacy.private_client import PrivateFederatedClient


TRAIN_PATH = Path("data/processed/train.npz")
PARTITION_PATH = Path(
    "data/client_partitions/clients_5_alpha_0.5.json"
)

ROUNDS = 5
LOCAL_EPOCHS = 1
BATCH_SIZE = 32
NOISE_MULTIPLIER = 1.2
MAX_GRAD_NORM = 1.0
SEED = 42


def weighted_average(states, sizes):
    total = sum(sizes)
    result = {}

    for key in states[0]:
        result[key] = sum(
            state[key] * (size / total)
            for state, size in zip(states, sizes)
        )

    return result


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    with np.load(TRAIN_PATH, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.float32).reshape(-1)

    with PARTITION_PATH.open() as file:
        config = json.load(file)

    clients = []

    for entry in config["clients"]:
        indices = np.asarray(
            entry["train_indices"], dtype=np.int64
        )

        client = PrivateFederatedClient(
            client_id=entry["client_id"],
            X=np.ascontiguousarray(X[indices]),
            y=np.ascontiguousarray(y[indices]),
            batch_size=BATCH_SIZE,
            noise_multiplier=NOISE_MULTIPLIER,
            max_grad_norm=MAX_GRAD_NORM,
        )

        clients.append(client)

    global_model = CNNLSTM()

    # Convert the server model to the same DP-compatible
    # architecture used by the private clients.
    from opacus.validators import ModuleValidator

    global_model = ModuleValidator.fix(global_model)
    ModuleValidator.validate(global_model, strict=True)

    # The server model itself is not trained on raw data.
    # It is used for model aggregation and distribution.
    global_state = {
        name: value.detach().clone()
        for name, value in global_model.state_dict().items()
    }

    # One shared delta for straightforward reporting.
    # This is a conservative example policy based on the
    # smallest client, not a universal DP rule.
    min_client_size = min(c.num_samples for c in clients)
    delta = 1.0 / (min_client_size ** 1.1)

    history = []

    for round_number in range(1, ROUNDS + 1):
        states = []
        sizes = []

        print(f"\nDP-FedAvg round {round_number}/{ROUNDS}")

        for client in clients:
            client.set_global_parameters(global_state)

            loss = client.train_round(
                local_epochs=LOCAL_EPOCHS
            )

            states.append(client.get_parameters())
            sizes.append(client.num_samples)

            epsilon = client.get_epsilon(delta)

            print(
                f"{client.client_id} | "
                f"loss={loss:.5f} | "
                f"epsilon={epsilon:.4f}"
            )

        global_state = weighted_average(states, sizes)

        global_model.load_state_dict(global_state)

        epsilon_values = {
            client.client_id: client.get_epsilon(delta)
            for client in clients
        }

        history.append({
            "round": round_number,
            "client_epsilons": epsilon_values,
            "maximum_client_epsilon": max(
                epsilon_values.values()
            ),
        })

    output_dir = Path("results")
    (output_dir / "models").mkdir(
        parents=True, exist_ok=True
    )
    (output_dir / "metrics").mkdir(
        parents=True, exist_ok=True
    )

    torch.save(
        global_model.state_dict(),
        output_dir / "models/dp_fedavg_global.pt"
    )

    report = {
        "algorithm": "DP-FedAvg",
        "rounds": ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm": MAX_GRAD_NORM,
        "delta": delta,
        "accountant": "rdp",
        "privacy_unit": "one consumer",
        "history": history,
    }

    with (
        output_dir / "metrics/dp_fedavg.json"
    ).open("w") as file:
        json.dump(report, file, indent=2)

    print("\nDP-FedAvg experiment completed.")


if __name__ == "__main__":
    main()
