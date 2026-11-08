
#!/usr/bin/env python3
"""
Local-Only and FedAvg baselines for APP-FL.

Run from project root:

python scripts/train_federated_baselines.py --mode local
python scripts/train_federated_baselines.py --mode fedavg

Uses:
    data/processed/train.npz
    data/processed/validation.npz
    data/client_partitions/clients_5_alpha_0.5.json

Validation only. Test data is intentionally not used.
"""

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from federated.fedprox import (
    snapshot_global_parameters,
    fedprox_penalty,
    compute_client_drift
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.cnn_lstm import CNNLSTM
from losses.class_balanced_focal import build_loss


TRAIN_PATH = Path("data/processed/train.npz")
VAL_PATH = Path("data/processed/validation.npz")
PARTITION_PATH = Path(
    "data/client_partitions/clients_5_alpha_0.5.json"
)
MODEL_DIR = Path("results/models")
METRIC_DIR = Path("results/metrics")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_npz(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"]).reshape(-1)

    if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
        raise ValueError(f"Invalid dataset shape in {path}")

    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite features in {path}")

    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"Invalid labels in {path}")

    return X, y.astype(np.float32)


def load_partitions(path, num_samples):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    clients = config["clients"]
    partitions = {}

    for client in clients:
        cid = client["client_id"]
        indices = np.asarray(
            client["train_indices"], dtype=np.int64
        )

        if cid in partitions:
            raise ValueError(f"Duplicate client ID: {cid}")

        if len(indices) == 0:
            raise ValueError(f"Empty client: {cid}")

        partitions[cid] = indices

    if len(partitions) != int(config["num_clients"]):
        raise ValueError("Client count mismatch")

    combined = np.concatenate(list(partitions.values()))

    if not np.array_equal(
        np.sort(combined), np.arange(num_samples)
    ):
        raise ValueError(
            "Partitions must assign every training row exactly once"
        )

    return partitions, config


def make_loader(X, y, indices=None, batch_size=32,
                shuffle=False, seed=42):
    if indices is not None:
        X = X[indices]
        y = y[indices]

    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X)),
        torch.from_numpy(np.ascontiguousarray(y)),
    )

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )




def train_local(
    model,
    loader,
    epochs,
    lr,
    device,
    criterion,
    global_parameters=None,
    mu=0.0,
):
    """
    Train one client.

    mu=0:
        FedAvg-style local training.

    mu>0:
        FedProx local training.

    global_parameters:
        Frozen snapshot of the global model at the
        beginning of the current communication round.
    """

    if mu < 0:
        raise ValueError("mu must be non-negative.")

    if mu > 0 and global_parameters is None:
        raise ValueError(
            "FedProx requires global model parameters."
        )

    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
    )

    total_classification_loss = 0.0
    total_proximal_loss = 0.0
    total_samples = 0

    for epoch in range(epochs):
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(X)

            classification_loss = criterion(logits, y)

            if mu > 0:
                proximal_loss = fedprox_penalty(
                    model,
                    global_parameters,
                    mu,
                )
            else:
                proximal_loss = classification_loss.new_zeros(())

            total_loss = (
                classification_loss + proximal_loss
            )

            if not torch.isfinite(total_loss):
                raise RuntimeError(
                    "Non-finite FedProx training loss."
                )

            total_loss.backward()
            optimizer.step()

            batch_size = len(y)

            total_classification_loss += (
                classification_loss.item() * batch_size
            )
            total_proximal_loss += (
                proximal_loss.item() * batch_size
            )
            total_samples += batch_size

    return {
        "classification_loss": (
            total_classification_loss / total_samples
        ),
        "proximal_loss": (
            total_proximal_loss / total_samples
        ),
        "total_loss": (
            (total_classification_loss + total_proximal_loss)
            / total_samples
        ),
    }


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels = []
    scores = []

    for X, y in loader:
        logits = model(X.to(device))
        prob = torch.sigmoid(logits)

        labels.append(y.numpy())
        scores.append(prob.cpu().numpy())

    return np.concatenate(labels), np.concatenate(scores)


def evaluate(y, scores, threshold=0.5):
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "pr_auc": (
            float(average_precision_score(y, scores))
            if len(np.unique(y)) == 2 else None
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(y, predictions)),
        "fpr": float(fp / (fp + tn)) if fp + tn else None,
        "threshold": float(threshold),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def weighted_average(client_states, client_sizes):
    """Sample-count-weighted aggregation of model parameters."""

    total = sum(client_sizes)

    if total <= 0:
        raise ValueError("Total client sample count must be positive")

    result = {}

    keys = client_states[0].keys()

    for key in keys:
        tensors = [state[key] for state in client_states]

        if not all(t.is_floating_point() for t in tensors):
            raise TypeError(
                f"Unsupported non-floating model state: {key}"
            )

        accumulator = torch.zeros_like(tensors[0])

        for tensor, size in zip(tensors, client_sizes):
            accumulator += tensor * (size / total)

        result[key] = accumulator

    return result


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_local_only(
    partitions, X_train, y_train, val_loader,
    initial_state, args, device, criterion
):
    results = {}
    start = time.perf_counter()

    for i, (cid, indices) in enumerate(partitions.items()):
        print(f"\nTraining local-only {cid}")

        model = CNNLSTM().to(device)
        model.load_state_dict(copy.deepcopy(initial_state))

        loader = make_loader(
            X_train, y_train, indices,
            batch_size=args.batch_size,
            shuffle=True,
            seed=args.seed + i,
        )

        losses = train_local(
            model, loader, args.local_epochs,
            args.lr, device, criterion, mu = 0.0
        )
        
        loss = losses["classification_loss"]

        y_val, scores = predict(model, val_loader, device)
        metrics = evaluate(y_val, scores)

        results[cid] = {
            "num_samples": len(indices),
            "training_loss": loss,
            "validation": metrics,
        }

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            model.state_dict(),
            MODEL_DIR / f"local_only_{args.loss}_{cid}.pt"
        )

        print(
            f"{cid} | loss={loss:.4f} | "
            f"val PR-AUC={metrics['pr_auc']}"
        )

    valid_ap = [
        r["validation"]["pr_auc"]
        for r in results.values()
        if r["validation"]["pr_auc"] is not None
    ]

    summary = {
        "mode": "local_only",
        "clients": results,
        "mean_validation_pr_auc": (
            float(np.mean(valid_ap)) if valid_ap else None
        ),
        "std_validation_pr_auc": (
            float(np.std(valid_ap)) if valid_ap else None
        ),
        "training_seconds": time.perf_counter() - start,
    }

    save_json(
        METRIC_DIR / f"local_only_{args.loss}_results.json",
        summary,
    )

    return summary


def run_fedavg(
    partitions, X_train, y_train, val_loader,
    initial_state, args, device, criterion
):
    global_model = CNNLSTM().to(device)
    global_model.load_state_dict(copy.deepcopy(initial_state))

    history = []
    start = time.perf_counter()

    for round_number in range(1, args.rounds + 1):
        print(f"\nFedAvg round {round_number}/{args.rounds}")

        global_state = copy.deepcopy(
            global_model.state_dict()
        )

        local_states = []
        local_sizes = []
        round_losses = []

        for i, (cid, indices) in enumerate(partitions.items()):
            local_model = CNNLSTM().to(device)
            local_model.load_state_dict(
                copy.deepcopy(global_state)
            )

            loader = make_loader(
                X_train, y_train, indices,
                batch_size=args.batch_size,
                shuffle=True,
                seed=args.seed + round_number * 1000 + i,
            )

            losses = train_local(
                local_model,
                loader,
                args.local_epochs,
                args.lr,
                device,
                criterion,
                mu = 0.0
            )
            
            loss = losses["classification_loss"]

            local_states.append(
                {
                    key: value.detach().cpu().clone()
                    for key, value in
                    local_model.state_dict().items()
                }
            )

            local_sizes.append(len(indices))
            round_losses.append(loss)

            print(
                f"  {cid}: samples={len(indices)}, "
                f"loss={loss:.4f}"
            )

            del local_model

        aggregated_state = weighted_average(
            local_states, local_sizes
        )

        global_model.load_state_dict(aggregated_state)

        y_val, scores = predict(
            global_model, val_loader, device
        )

        metrics = evaluate(y_val, scores)

        record = {
            "round": round_number,
            "mean_client_loss": float(
                np.average(round_losses, weights=local_sizes)
            ),
            "validation": metrics,
        }

        history.append(record)

        print(
            f"Round {round_number} | "
            f"validation PR-AUC={metrics['pr_auc']} | "
            f"F1={metrics['f1']:.4f}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        global_model.state_dict(),
        MODEL_DIR / f"fedavg_{args.loss}_global.pt"
    )

    result = {
        "mode": "fedavg",
        "num_clients": len(partitions),
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "training_seconds": time.perf_counter() - start,
        "history": history,
        "loss": args.loss,
        "beta": args.beta,
        "gamma": args.gamma,
        "partition": str(args.partition),
        "seed": args.seed,
    }

    save_json(
        METRIC_DIR / f"fedavg_{args.loss}_results.json",
        result,
    )

    return result



def run_fedprox(
    partitions,
    X_train,
    y_train,
    val_loader,
    initial_state,
    args,
    device,
    criterion,
):
    """
    Federated Proximal Optimization.

    All clients participate in every round.
    Server aggregation uses sample-count-weighted averaging.
    """

    global_model = CNNLSTM().to(device)
    global_model.load_state_dict(
        copy.deepcopy(initial_state)
    )

    history = []
    best_validation_ap = -1.0
    best_round = 0

    partition_tag = args.partition.stem

    run_name = (
        f"fedprox_{partition_tag}"
        f"_mu_{args.mu:g}"
        f"_{args.loss}"
        f"_seed_{args.seed}"
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    best_model_path = MODEL_DIR / f"{run_name}_best.pt"
    final_model_path = MODEL_DIR / f"{run_name}_final.pt"

    start = time.perf_counter()

    for round_number in range(1, args.rounds + 1):
        print(
            f"\nFedProx round "
            f"{round_number}/{args.rounds} "
            f"| mu={args.mu}"
        )

        # Global model at the start of this round.
        global_state = copy.deepcopy(
            global_model.state_dict()
        )

        client_states = []
        client_sizes = []
        classification_losses = []
        proximal_losses = []

        for i, (cid, indices) in enumerate(
            partitions.items()
        ):
            # Initialize local model from current global model.
            local_model = CNNLSTM().to(device)
            local_model.load_state_dict(
                copy.deepcopy(global_state)
            )

            # Snapshot the global reference ONCE per client
            # at the beginning of this communication round.
            global_parameters = (
                snapshot_global_parameters(local_model)
            )

            loader = make_loader(
                X_train,
                y_train,
                indices,
                batch_size=args.batch_size,
                shuffle=True,
                seed=(
                    args.seed
                    + round_number * 1000
                    + i
                ),
            )

            losses = train_local(
                model=local_model,
                loader=loader,
                epochs=args.local_epochs,
                lr=args.lr,
                device=device,
                criterion=criterion,
                global_parameters=global_parameters,
                mu=args.mu,
            )

            client_states.append({
                key: value.detach().cpu().clone()
                for key, value in
                local_model.state_dict().items()
            })

            client_sizes.append(len(indices))
            classification_losses.append(
                losses["classification_loss"]
            )
            proximal_losses.append(
                losses["proximal_loss"]
            )

            print(
                f"  {cid} | "
                f"samples={len(indices)} | "
                f"class_loss="
                f"{losses['classification_loss']:.5f} | "
                f"prox_loss="
                f"{losses['proximal_loss']:.5f}"
            )
            
            drift = compute_client_drift(
                local_model,
                global_parameters,
            )

            print(f"  Client drift: {drift:.6f}")

            del local_model

        # Same sample-count-weighted aggregation as
        # the existing FedAvg baseline.
        aggregated_state = weighted_average(
            client_states,
            client_sizes,
        )

        global_model.load_state_dict(
            aggregated_state
        )

        # Evaluate the global model using validation data.
        y_val, scores = predict(
            global_model,
            val_loader,
            device,
        )

        metrics = evaluate(
            y_val,
            scores,
            threshold=0.5,
        )

        mean_classification_loss = float(
            np.average(
                classification_losses,
                weights=client_sizes,
            )
        )

        mean_proximal_loss = float(
            np.average(
                proximal_losses,
                weights=client_sizes,
            )
        )

        record = {
            "round": round_number,
            "classification_loss": mean_classification_loss,
            "proximal_loss": mean_proximal_loss,
            "validation": metrics,
        }

        history.append(record)

        current_ap = metrics["pr_auc"]

        if (
            current_ap is not None
            and current_ap > best_validation_ap
        ):
            best_validation_ap = current_ap
            best_round = round_number

            torch.save(
                global_model.state_dict(),
                best_model_path,
            )

        print(
            f"Round {round_number} | "
            f"Val PR-AUC={current_ap} | "
            f"F1={metrics['f1']:.4f}"
        )

    training_seconds = time.perf_counter() - start

    torch.save(
        global_model.state_dict(),
        final_model_path,
    )

    result = {
        "algorithm": "FedProx",
        "partition": str(args.partition),
        "num_clients": len(partitions),
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "mu": args.mu,
        "loss": args.loss,
        "beta": args.beta,
        "gamma": args.gamma,
        "seed": args.seed,
        "best_round": best_round,
        "best_validation_pr_auc": best_validation_ap,
        "training_seconds": training_seconds,
        "best_model_path": str(best_model_path),
        "final_model_path": str(final_model_path),
        "history": history,
    }

    save_json(
        METRIC_DIR / f"{run_name}_results.json",
        result,
    )

    return result



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["local", "fedavg", "fedprox"],
        required=True,
    )
    parser.add_argument(
        "--partition",
        type=Path,
        default=PARTITION_PATH,
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument(
        "--local-epochs", type=int, default=1
    )
    parser.add_argument(
        "--batch-size", type=int, default=32
    )
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument(
        "--loss",
        choices=["bce", "weighted_bce", "focal", "cb_focal"],
        default="bce",
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.9999,
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=2.0,
    )
    
    parser.add_argument(
        "--mu",
        type=float,
        default=0.01,
        help="FedProx proximal coefficient.",
    )

    args = parser.parse_args()
    
    if args.mu < 0:
        parser.error("--mu must be non-negative.")

    if args.rounds < 1 or args.local_epochs < 1:
        raise ValueError("Rounds and local epochs must be positive")

    if args.batch_size < 1 or args.lr <= 0:
        raise ValueError("Invalid batch size or learning rate")

    set_seed(args.seed)
    device = torch.device("cpu")

    X_train, y_train = load_npz(TRAIN_PATH)
    X_val, y_val = load_npz(VAL_PATH)
    
    criterion = build_loss(
        loss_name=args.loss,
        training_labels=y_train,
        beta=args.beta,
        gamma=args.gamma,
    ).to(device)

    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError("Train/validation feature count mismatch")

    if len(np.unique(y_val)) != 2:
        raise ValueError(
            "Validation must contain both classes for PR-AUC"
        )

    partitions, config = load_partitions(
        args.partition, len(y_train)
    )

    val_loader = make_loader(
        X_val, y_val,
        batch_size=args.batch_size,
        shuffle=False,
    )

    initial_model = CNNLSTM().to(device)
    initial_state = copy.deepcopy(
        initial_model.state_dict()
    )

    print("Mode:", args.mode)
    print("Device:", device)
    print("Clients:", len(partitions))
    print("Partition:", args.partition)
    print("Alpha:", config.get("alpha"))
    print("Training consumers:", len(y_train))
    
    if args.mode == "local":
        run_local_only(
            partitions,
            X_train,
            y_train,
            val_loader,
            initial_state,
            args,
            device,
            criterion,
        )

    elif args.mode == "fedavg":
        run_fedavg(
            partitions,
            X_train,
            y_train,
            val_loader,
            initial_state,
            args,
            device,
            criterion,
        )

    elif args.mode == "fedprox":
        run_fedprox(
            partitions,
            X_train,
            y_train,
            val_loader,
            initial_state,
            args,
            device,
            criterion,
        )


    print("\nExperiment completed successfully")


if __name__ == "__main__":
    main()
