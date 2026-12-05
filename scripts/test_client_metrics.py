# scripts/test_client_metrics.py

import json

import numpy as np

from evaluation.client_metrics import (
    compute_client_metrics,
    summarize_all_clients,
)


def main():

    client_data = {
        "client_000": {
            "y_true": [0, 0, 1, 1, 0, 1],
            "y_prob": [0.1, 0.2, 0.9, 0.8, 0.3, 0.7],
        },

        "client_001": {
            "y_true": [0, 1, 0, 1, 0, 1],
            "y_prob": [0.2, 0.4, 0.3, 0.8, 0.6, 0.7],
        },

        "client_002": {
            "y_true": [0, 0, 0, 0, 0],
            "y_prob": [0.1, 0.2, 0.3, 0.1, 0.4],
        },
    }

    results = []

    for client_id, data in client_data.items():

        metrics = compute_client_metrics(
            client_id=client_id,
            y_true=np.array(data["y_true"]),
            y_prob=np.array(data["y_prob"]),
            threshold=0.5,
        )

        results.append(metrics)

        print(
            json.dumps(
                metrics,
                indent=4,
                allow_nan=False,
            )
        )

    summary = summarize_all_clients(results)

    print("\nCLIENT PERFORMANCE SUMMARY\n")

    print(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False,
        )
    )

    # Validate important edge cases.

    assert results[0]["f1"] == 1.0

    assert results[2]["roc_auc"] is None

    assert results[2]["average_precision"] is None

    assert results[2]["recall"] is None

    assert summary["roc_auc"]["n_valid_clients"] == 2

    assert summary["roc_auc"]["n_excluded_clients"] == 1

    print("\nAll client metrics tests passed.")


if __name__ == "__main__":
    main()