
#!/usr/bin/env python3
"""
APP-FL experimental matrix runner.

Runs existing training scripts sequentially.

Usage:
    python -m experiments.run_matrix --phase imbalance
    python -m experiments.run_matrix --phase fedprox
    python -m experiments.run_matrix --phase privacy
    python -m experiments.run_matrix --phase final

    # Preview without executing
    python -m experiments.run_matrix --phase final --dry-run
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "results" / "experiment_runs"

CLIENT_COUNTS = [5, 10, 20]
ALPHAS = [0.1, 0.5, 1.0]
SEEDS = [42, 123, 2026]


def partition_path(clients, alpha):
    return (
        f"data/client_partitions/"
        f"clients_{clients}_alpha_{alpha:.1f}.json"
    )


def make_command(script, **kwargs):
    command = [sys.executable, str(ROOT / script)]

    for name, value in kwargs.items():
        flag = "--" + name.replace("_", "-")
        command.extend([flag, str(value)])

    return command


def build_experiments(phase):
    experiments = []

    base_partition = partition_path(5, 0.5)

    if phase == "imbalance":
        for loss in [
            "bce",
            "weighted_bce",
            "focal",
            "cb_focal",
        ]:
            experiments.append(
                make_command(
                    "scripts/train_federated_baselines.py",
                    mode="fedavg",
                    partition=base_partition,
                    loss=loss,
                    beta=0.9999,
                    gamma=2.0,
                    rounds=10,
                    local_epochs=1,
                    seed=42,
                )
            )

    elif phase == "fedprox":
        for clients in CLIENT_COUNTS:
            for alpha in ALPHAS:
                partition = partition_path(clients, alpha)

                # FedAvg reference
                experiments.append(
                    make_command(
                        "scripts/train_federated_baselines.py",
                        mode="fedavg",
                        partition=partition,
                        loss="cb_focal",
                        rounds=10,
                        local_epochs=1,
                        seed=42,
                    )
                )

                for mu in [0.001, 0.01, 0.1]:
                    experiments.append(
                        make_command(
                            "scripts/train_federated_baselines.py",
                            mode="fedprox",
                            partition=partition,
                            loss="cb_focal",
                            mu=mu,
                            rounds=10,
                            local_epochs=1,
                            seed=42,
                        )
                    )

    elif phase == "privacy":
        for sigma in [0.8, 1.2, 1.6, 2.0]:
            experiments.append(
                make_command(
                    "scripts/train_appfl.py",
                    partition=base_partition,
                    rounds=10,
                    local_epochs=1,
                    batch_size=16,
                    mu=0.01,
                    sigma=sigma,
                    clip=1.0,
                    seed=42,
                )
            )

    elif phase == "final":
        for clients in CLIENT_COUNTS:
            for alpha in ALPHAS:
                partition = partition_path(clients, alpha)

                for seed in SEEDS:
                    for mu in [0.0, 0.01]:
                        experiments.append(
                            make_command(
                                "scripts/train_appfl.py",
                                partition=partition,
                                rounds=10,
                                local_epochs=1,
                                batch_size=16,
                                mu=mu,
                                sigma=1.2,
                                clip=1.0,
                                seed=seed,
                            )
                        )

    return experiments


def experiment_id(command):
    # Use relative script path to avoid tying IDs
    # to a particular Python interpreter location.
    normalized = command.copy()
    normalized[0] = "python"

    payload = json.dumps(
        normalized,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()[:16]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def execute(command, phase, dry_run=False):
    run_id = experiment_id(command)
    run_dir = RUN_ROOT / phase / run_id

    metadata_path = run_dir / "metadata.json"
    log_path = run_dir / "console.log"

    if dry_run:
        print(f"[PREVIEW] {run_id}")
        print(" ".join(command))
        return

    run_dir.mkdir(parents=True, exist_ok=True)

    if metadata_path.exists():
        with metadata_path.open() as file:
            previous = json.load(file)

        if previous.get("status") == "completed":
            print(f"[SKIP] {run_id}")
            return

    metadata = {
        "run_id": run_id,
        "phase": phase,
        "command": command,
        "status": "running",
        "started_at": utc_now(),
    }

    with metadata_path.open("w") as file:
        json.dump(metadata, file, indent=2)

    print(f"\n[RUN] {run_id}")
    print(" ".join(command), flush=True)

    try:
        with log_path.open("w") as logfile:
            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=logfile,
                stderr=subprocess.STDOUT,
                check=False,
                env=os.environ.copy(),
            )

        metadata["return_code"] = result.returncode
        metadata["status"] = (
            "completed"
            if result.returncode == 0
            else "failed"
        )

    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = repr(error)

    metadata["finished_at"] = utc_now()

    with metadata_path.open("w") as file:
        json.dump(metadata, file, indent=2)

    print(
        f"[{metadata['status'].upper()}] "
        f"{run_id} | log={log_path}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--phase",
        choices=[
            "imbalance",
            "fedprox",
            "privacy",
            "final",
        ],
        required=True,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    experiments = build_experiments(args.phase)

    print("Phase:", args.phase)
    print("Total experiments:", len(experiments))

    for command in experiments:
        execute(
            command,
            phase=args.phase,
            dry_run=args.dry_run,
        )

    print("\nMatrix execution finished.")


if __name__ == "__main__":
    main()
