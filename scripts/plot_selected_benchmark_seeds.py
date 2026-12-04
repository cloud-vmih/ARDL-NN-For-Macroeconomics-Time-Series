"""Plot per-seed RMSE for configurations selected by mean validation RMSE."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    selected = pd.read_csv(args.run_dir / "selected_configurations.csv")
    metrics = pd.read_csv(args.run_dir / "all_config_seed_metrics.csv")
    chosen = metrics.merge(selected[["pipeline", "configuration_id"]], on=["pipeline", "configuration_id"], validate="many_to_one")
    seeds = sorted(chosen.seed.dropna().astype(int).unique())
    names = {"ardl_ffnn_no_vmd": "ARDL–FFNN", "lstm": "LSTM", "varnn": "VAR–NN"}
    colors = ["#0072B2", "#009E73", "#D55E00"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, constrained_layout=True)
    positions = np.arange(len(seeds))
    for ax, split in zip(axes, ("validation", "test")):
        part = chosen[chosen.split.eq(split)]
        for i, (pipeline, name) in enumerate(names.items()):
            rows = part[part.pipeline.eq(pipeline)].set_index("seed").reindex(seeds)
            if rows.RMSE.isna().any():
                raise ValueError(f"Missing seed metrics for {pipeline}/{split}")
            config = selected.loc[selected.pipeline.eq(pipeline), "configuration_id"].iloc[0]
            width = config.split("_")[0][1:]
            x = positions + (i - 1) * .24
            bars = ax.bar(x, rows.RMSE, width=.22, color=colors[i], label=f"{name} ({width} units)")
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=3, rotation=90)
            ax.axhline(rows.RMSE.mean(), color=colors[i], linewidth=.9, linestyle=":", alpha=.65)
        naive = part.loc[part.pipeline.eq("naive_last_observation"), "RMSE"]
        if len(naive) != 1:
            raise ValueError("Expected one deterministic naive metric per split")
        ax.axhline(naive.iloc[0], color="#555555", linestyle="--", linewidth=1.3, label=f"Naïve: {naive.iloc[0]:.3f}")
        ax.set_xticks(positions, seeds)
        ax.set_xlabel("Random seed")
        ax.set_title("Validation RMSE" if split == "validation" else "Test RMSE")
        ax.set_ylim(0, max(chosen.RMSE.max() * 1.14, .95))
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", fontsize=8, ncol=2)
    axes[0].set_ylabel("RMSE (lower is better)")
    fig.suptitle("CPI benchmark — configurations selected by mean validation RMSE\nLR = 0.0003; dotted lines = neural mean across five seeds", fontsize=12)
    output = args.run_dir / "figures"
    output.mkdir(exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"selected_configuration_seed_rmse.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    chosen.to_csv(output / "selected_configuration_seed_plot_data.csv", index=False)
    print(output / "selected_configuration_seed_rmse.png")


if __name__ == "__main__":
    main()
