import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    ROOT / "results" / "evaluation" / "client_level"
)

PLOTS_DIR = (
    ROOT / "results" / "plots" / "client_level"
)


def save_figure(fig, path):

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {path.name}")


def plot_client_metric(
    df,
    metric,
    output_dir,
):

    fig, ax = plt.subplots(figsize=(11, 6))

    for model, group in df.groupby("model"):

        group = group.sort_values("client_id")

        ax.plot(
            group["client_id"],
            group[metric],
            marker="o",
            label=model,
        )

    ax.set_xlabel("Federated client")

    ax.set_ylabel(
        metric.replace("_", " ").title()
    )

    ax.set_title(
        f"Client-Level {metric.replace('_', ' ').title()}"
    )

    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(
        fig,
        output_dir / f"client_{metric}.png",
    )


def plot_matrix_sensitivity(
    df,
    metric,
    statistic,
    x_variable,
    output_dir,
):

    subset = df[df["metric"] == metric].copy()

    if subset.empty:
        return

    # Keep alpha fixed for scalability plots,
    # and client count fixed for alpha plots.

    if x_variable == "alpha":

        panel_variable = "clients"

    else:

        panel_variable = "alpha"

    for panel, panel_data in subset.groupby(
        panel_variable
    ):

        fig, ax = plt.subplots(figsize=(9, 6))

        for mu, group in panel_data.groupby("mu"):

            stats = (
                group.groupby(x_variable)[statistic]
                .agg(["mean", "std", "count"])
                .reset_index()
                .sort_values(x_variable)
            )

            ax.errorbar(
                stats[x_variable],
                stats["mean"],
                yerr=stats["std"].fillna(0),
                marker="o",
                capsize=4,
                label=f"mu={mu}",
            )

        ax.set_xlabel(x_variable.title())

        ax.set_ylabel(
            f"{metric} - {statistic}"
        )

        ax.set_title(
            f"APP-FL: {panel_variable}={panel}"
        )

        ax.grid(alpha=0.25)
        ax.legend()

        save_figure(
            fig,
            output_dir / (
                f"{x_variable}_{metric}_{statistic}"
                f"_{panel_variable}_{panel}.png"
            ),
        )


def plot_model_summary(
    df,
    metric,
    statistic,
    output_dir,
):

    subset = df[df["metric"] == metric]

    if subset.empty:
        return

    if subset["model"].duplicated().any():
        raise ValueError(
            "Model comparison requires one run per model."
        )

    subset = subset.dropna(subset=[statistic])

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        subset["model"],
        subset[statistic],
    )

    ax.set_ylabel(statistic.replace("_", " ").title())

    ax.set_title(
        f"{metric.replace('_', ' ').title()} Comparison"
    )

    ax.tick_params(axis="x", rotation=35)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        output_dir / f"{metric}_{statistic}.png",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=["comparison", "matrix"],
        required=True,
    )

    parser.add_argument(
        "--output-name",
        required=True,
    )

    args = parser.parse_args()

    clients = pd.concat([
        pd.read_csv(
            RESULTS_DIR / run / "per_client_metrics.csv"
        )
        for run in args.runs
    ], ignore_index=True)

    summaries = pd.concat([
        pd.read_csv(
            RESULTS_DIR / run / "experiment_summary.csv"
        )
        for run in args.runs
    ], ignore_index=True)

    output_dir = PLOTS_DIR / args.output_name

    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}"
        )

    output_dir.mkdir(parents=True)

    if args.mode == "comparison":

        for key in [
            "clients",
            "alpha",
            "partition_source_sha256",
            "test_partition_seed",
            "threshold_policy",
        ]:

            if clients[key].nunique(dropna=False) != 1:

                raise ValueError(
                    f"Incompatible comparison: {key}"
                )

        if clients.duplicated(
            ["model", "client_id"]
        ).any():

            raise ValueError(
                "Select only one run per model."
            )

        for metric in [
            "average_precision",
            "recall",
            "f1",
            "roc_auc",
        ]:

            plot_client_metric(
                clients,
                metric,
                output_dir,
            )

        for metric in [
            "average_precision",
            "recall",
            "f1",
        ]:

            for statistic in [
                "macro_mean",
                "worst_client_value",
                "fairness_gap",
                "jains_fairness_index",
            ]:

                plot_model_summary(
                    summaries,
                    metric,
                    statistic,
                    output_dir,
                )

        summaries.to_csv(
            output_dir / "model_comparison.csv",
            index=False,
        )

    else:

        for metric in [
            "average_precision",
            "recall",
            "f1",
        ]:

            for statistic in [
                "macro_mean",
                "worst_client_value",
                "fairness_gap",
            ]:

                for variable in ["alpha", "clients"]:

                    plot_matrix_sensitivity(
                        summaries,
                        metric,
                        statistic,
                        variable,
                        output_dir,
                    )

        aggregated = (
            summaries.groupby([
                "clients",
                "alpha",
                "mu",
                "metric",
            ])[[
                "macro_mean",
                "weighted_mean",
                "worst_client_value",
                "fairness_gap",
                "jains_fairness_index",
            ]]
            .agg(["mean", "std", "count"])
        )

        aggregated.to_csv(
            output_dir / "seed_aggregated_results.csv"
        )


if __name__ == "__main__":
    main()