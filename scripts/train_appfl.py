
#!/usr/bin/env python3

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from opacus.validators import ModuleValidator

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from models.cnn_lstm import CNNLSTM
from privacy.appfl_client import APPFLClient

from scripts.train_federated_baselines import (
    load_npz,
    load_partitions,
    make_loader,
    predict,
    evaluate,
    weighted_average,
    save_json,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--partition",
        type=Path,
        default=Path(
            "data/client_partitions/"
            "clients_5_alpha_0.5.json"
        ),
    )

    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)

    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--sigma", type=float, default=1.2)
    parser.add_argument("--clip", type=float, default=1.0)

    parser.add_argument("--beta", type=float, default=0.9999)
    parser.add_argument("--gamma", type=float, default=2.0)

    parser.add_argument(
        "--public-normal-count",
        type=int,
        default=950,
    )
    parser.add_argument(
        "--public-theft-count",
        type=int,
        default=50,
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.rounds < 1 or args.local_epochs < 1:
        parser.error("Rounds and local epochs must be positive.")

    if args.batch_size < 1 or args.lr <= 0:
        parser.error("Invalid batch size or learning rate.")

    if args.mu < 0 or args.sigma <= 0 or args.clip <= 0:
        parser.error("Invalid proximal or DP parameters.")

    if (
        args.public_normal_count < 1
        or args.public_theft_count < 1
    ):
        parser.error("Public reference counts must be positive.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cpu")

    X_train, y_train = load_npz(
        Path("data/processed/train.npz")
    )

    X_val, y_val = load_npz(
        Path("data/processed/validation.npz")
    )

    partitions, partition_config = load_partitions(
        args.partition,
        len(y_train),
    )

    val_loader = make_loader(
        X_val,
        y_val,
        batch_size=32,
        shuffle=False,
    )

    # Server model must have the same architecture and
    # state-dictionary keys as the private client models.
    global_model = ModuleValidator.fix(CNNLSTM())
    ModuleValidator.validate(global_model, strict=True)

    global_state = copy.deepcopy(
        global_model.state_dict()
    )

    clients = []

    for client_id, indices in partitions.items():
        client = APPFLClient(
            client_id=client_id,
            X=np.ascontiguousarray(X_train[indices]),
            y=np.ascontiguousarray(y_train[indices]),
            batch_size=args.batch_size,
            learning_rate=args.lr,
            noise_multiplier=args.sigma,
            max_grad_norm=args.clip,
            beta=args.beta,
            gamma=args.gamma,
            public_class_counts=(
                args.public_normal_count,
                args.public_theft_count,
            ),
        )
        clients.append(client)

    # Illustrative delta policy.
    # Treat dataset sizes as public for this simulation.
    delta = float(len(y_train) ** -1.1)

    run_name = (
        f"appfl_{args.partition.stem}"
        f"_mu{args.mu:g}"
        f"_sigma{args.sigma:g}"
        f"_clip{args.clip:g}"
        f"_beta{args.beta:g}"
        f"_gamma{args.gamma:g}"
        f"_r{args.rounds}"
        f"_e{args.local_epochs}"
        f"_seed{args.seed}"
    )

    model_dir = Path("results/models")
    metric_dir = Path("results/metrics")

    model_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    best_path = model_dir / f"{run_name}_best.pt"
    final_path = model_dir / f"{run_name}_final.pt"

    best_ap = -1.0
    best_round = None
    history = []

    start = time.perf_counter()

    print("Algorithm: APP-FL")
    print("Clients:", len(clients))
    print("Partition:", args.partition)
    print("Rounds:", args.rounds)
    print("FedProx mu:", args.mu)
    print("Noise multiplier:", args.sigma)
    print("Clipping norm:", args.clip)
    print("Delta:", delta)

    for round_number in range(1, args.rounds + 1):
        print(
            f"\nAPP-FL round "
            f"{round_number}/{args.rounds}"
        )

        local_states = []
        local_sizes = []
        client_results = {}

        for client in clients:
            client.set_global_parameters(global_state)

            loss = client.train_round(
                local_epochs=args.local_epochs,
                mu=args.mu,
            )

            local_states.append(
                client.get_parameters()
            )
            local_sizes.append(
                client.num_samples
            )

            epsilon = client.get_epsilon(delta)

            client_results[client.client_id] = {
                "num_samples": client.num_samples,
                "classification_loss": loss,
                "epsilon": epsilon,
            }

            print(
                f"  {client.client_id} | "
                f"loss={loss} | "
                f"epsilon={epsilon:.4f}"
            )

        # FedAvg-style sample-count aggregation.
        global_state = weighted_average(
            local_states,
            local_sizes,
        )

        global_model.load_state_dict(global_state)

        # Validation only; the test split stays untouched.
        y_true, scores = predict(
            global_model,
            val_loader,
            device,
        )

        metrics = evaluate(
            y_true,
            scores,
            threshold=0.5,
        )

        maximum_epsilon = max(
            result["epsilon"]
            for result in client_results.values()
        )

        history.append({
            "round": round_number,
            "validation": metrics,
            "clients": client_results,
            "maximum_client_epsilon": maximum_epsilon,
        })

        ap = metrics["pr_auc"]

        if ap is not None and ap > best_ap:
            best_ap = ap
            best_round = round_number

            torch.save(
                global_model.state_dict(),
                best_path,
            )

        print(
            f"Round {round_number} | "
            f"PR-AUC={ap} | "
            f"F1={metrics['f1']:.4f} | "
            f"max epsilon={maximum_epsilon:.4f}"
        )

    torch.save(
        global_model.state_dict(),
        final_path,
    )

    result = {
        "algorithm": "APP-FL",
        "architecture": "CNN-LSTM",
        "classification_loss": "CB-Focal",
        "optimizer": "plain SGD",
        "aggregation": "sample-count-weighted FedAvg",
        "privacy_mechanism": "Opacus DP-SGD",
        "privacy_accountant": "RDP",
        "privacy_unit": "one consumer",
        "secure_mode": False,
        "partition": str(args.partition),
        "partition_alpha": partition_config.get("alpha"),
        "num_clients": len(clients),
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "mu": args.mu,
        "sigma": args.sigma,
        "max_grad_norm": args.clip,
        "beta": args.beta,
        "gamma": args.gamma,
        "public_class_counts": [
            args.public_normal_count,
            args.public_theft_count,
        ],
        "delta": delta,
        "seed": args.seed,
        "best_round": best_round,
        "best_validation_pr_auc": best_ap,
        "training_seconds": time.perf_counter() - start,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(final_path),
        "history": history,
    }

    save_json(
        metric_dir / f"{run_name}.json",
        result,
    )

    print("\nAPP-FL TRAINING COMPLETED")
    print("Best validation round:", best_round)
    print("Best validation PR-AUC:", best_ap)
    print("Best checkpoint:", best_path)


if __name__ == "__main__":
    main()
