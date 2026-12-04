"""Plot all available five-seed test forecasts for the model comparison."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


COMMIT = "5f8a43aea7fc5947cddcbd0517ea3812a95a9864"
SHARED_FORECASTS = (
    "results/shared-mean-benchmark/20261031T205800425051Z_59ffef2e/"
    "benchmark_forecasts_comparison.csv"
)
SEEDS = [7, 42, 123, 2024, 2025]
STANDALONE_FORECASTS = {
    "GRU": "results/gru/us-unemployment-gru-5seeds/seed_{seed}/forecasts.csv",
    "MLP–ARX": (
        "results/mlp-arx/us-unemployment-mlp-arx-5seeds/seed_{seed}/forecasts.csv"
    ),
    "XGBoost": (
        "results/xgboost/us-unemployment-xgboost-5seeds/seed_{seed}/forecasts.csv"
    ),
}
PIPELINE_NAMES = {
    "naive_last_observation": "Naïve last observation",
    "varnn": "VAR–NN",
    "vmd_ardl_joint_select": "VMD–ARDL joint-select",
    "vmd_ardl_block_subset_proposed": "VMD–ARDL block-subset",
    "vmd_ardl_sequential_screen": "VMD–ARDL sequential",
    "ardl_ffnn_no_vmd": "ARDL–FFNN no-VMD",
    "lstm": "LSTM",
}
MODEL_ORDER = [
    "Naïve last observation",
    "VAR–NN",
    "VMD–ARDL joint-select",
    "VMD–ARDL block-subset",
    "VMD–ARDL sequential",
    "ARDL–FFNN no-VMD",
    "GRU",
    "LSTM",
    "MLP–ARX",
    "XGBoost",
]


def read_csv_from_commit(path: str) -> pd.DataFrame:
    raw = subprocess.check_output(["git", "show", f"{COMMIT}:{path}"])
    return pd.read_csv(io.BytesIO(raw))


def load_forecasts() -> dict[str, pd.DataFrame]:
    # This local comparison file contains the completed five-seed shared run.
    shared = pd.read_csv("benchmark_forecasts_comparison.csv")
    forecasts: dict[str, pd.DataFrame] = {}
    for pipeline, model_name in PIPELINE_NAMES.items():
        if pipeline == "vmd_ardl_block_subset_proposed":
            continue
        selected = shared.loc[
            (shared["pipeline"] == pipeline) & (shared["split"] == "test")
        ].copy()
        forecasts[model_name] = selected

    # The latest block-subset result has one seed only.
    latest_shared = read_csv_from_commit(SHARED_FORECASTS)
    forecasts["VMD–ARDL block-subset"] = latest_shared.loc[
        (latest_shared["pipeline"] == "vmd_ardl_block_subset_proposed")
        & (latest_shared["split"] == "test")
        & (latest_shared["seed"] == 7)
    ].copy()

    for model_name, path_template in STANDALONE_FORECASTS.items():
        seed_frames = []
        for seed in SEEDS:
            selected = read_csv_from_commit(path_template.format(seed=seed))
            seed_frames.append(selected.loc[selected["split"] == "test"].copy())
        forecasts[model_name] = pd.concat(seed_frames, ignore_index=True)

    reference: pd.DataFrame | None = None
    for model_name, frame in forecasts.items():
        frame["date"] = pd.to_datetime(frame["date"])
        frame.sort_values("date", inplace=True)
        frame.reset_index(drop=True, inplace=True)
        seed_count = frame["seed"].nunique(dropna=True)
        expected = 47 if seed_count in (0, 1) else 47 * 5
        if len(frame) != expected:
            raise ValueError(
                f"{model_name}: expected {expected} test observations, got {len(frame)}"
            )
        actual = frame[["date", "actual"]].drop_duplicates().reset_index(drop=True)
        if reference is None:
            reference = actual
        elif not (
            actual["date"].equals(reference["date"])
            and np.allclose(actual["actual"], reference["actual"])
        ):
            raise ValueError(f"{model_name}: test dates or actual values do not match")
    return forecasts


def rmse(frame: pd.DataFrame) -> float:
    error = frame["actual"].to_numpy() - frame["predicted"].to_numpy()
    return float(np.sqrt(np.mean(error**2)))


def mean_seed_rmse(frame: pd.DataFrame) -> float:
    if frame["seed"].nunique(dropna=True) <= 1:
        return rmse(frame)
    return float(frame.groupby("seed", dropna=True).apply(rmse, include_groups=False).mean())


def draw_forecast(ax: plt.Axes, frame: pd.DataFrame, model_name: str) -> None:
    actual = frame[["date", "actual"]].drop_duplicates().sort_values("date")
    ax.plot(
        actual["date"],
        actual["actual"],
        color="#111827",
        linewidth=2.3,
        label="Thực tế",
        zorder=4,
    )
    seed_values = sorted(frame["seed"].dropna().unique())
    if len(seed_values) > 1:
        colors = plt.cm.Blues(np.linspace(0.35, 0.85, len(seed_values)))
        for color, seed in zip(colors, seed_values, strict=True):
            seed_frame = frame.loc[frame["seed"] == seed].sort_values("date")
            ax.plot(
                seed_frame["date"],
                seed_frame["predicted"],
                color=color,
                linewidth=1.05,
                alpha=0.72,
                label=f"Seed {int(seed)}",
                zorder=1,
            )
        mean_forecast = (
            frame.groupby("date", as_index=False)["predicted"].mean().sort_values("date")
        )
        ax.plot(
            mean_forecast["date"],
            mean_forecast["predicted"],
            color="#dc2626",
            linewidth=2.0,
            linestyle="--",
            label="Trung bình 5 seed",
            zorder=3,
        )
        metric_label = f"RMSE TB 5 seed = {mean_seed_rmse(frame):.4f}"
    else:
        ax.plot(
            frame["date"],
            frame["predicted"],
            color="#dc2626",
            linewidth=1.8,
            linestyle="--",
            label="Dự báo",
            zorder=2,
        )
        run_label = "det." if not seed_values else "1 seed"
        metric_label = f"{run_label}, RMSE = {rmse(frame):.4f}"
    ax.set_title(f"{model_name}  |  {metric_label}", fontsize=11)
    ax.grid(True, color="#d1d5db", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Tỷ lệ thất nghiệp (%)")


def save_combined(forecasts: dict[str, pd.DataFrame], output_dir: Path) -> None:
    fig, axes = plt.subplots(5, 2, figsize=(16, 22), constrained_layout=True)
    for ax, model_name in zip(axes.flat, MODEL_ORDER, strict=True):
        draw_forecast(ax, forecasts[model_name], model_name)
    handles = [
        Line2D([0], [0], color="#111827", linewidth=2.3, label="Thực tế"),
        Line2D([0], [0], color="#3b82f6", linewidth=1.1, label="Từng seed"),
        Line2D(
            [0],
            [0],
            color="#dc2626",
            linewidth=2.0,
            linestyle="--",
            label="Trung bình 5 seed / dự báo 1 seed",
        ),
    ]
    labels = [handle.get_label() for handle in handles]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.012),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.suptitle(
        "Dự báo tỷ lệ thất nghiệp so với dữ liệu thực - 5 seed",
        fontsize=17,
        fontweight="bold",
    )
    fig.savefig(
        output_dir / "all_models_forecast_vs_actual_5seeds.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_individual(forecasts: dict[str, pd.DataFrame], output_dir: Path) -> None:
    for index, model_name in enumerate(MODEL_ORDER, start=1):
        fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
        draw_forecast(ax, forecasts[model_name], model_name)
        ax.legend(loc="best", frameon=False, ncol=2)
        ax.set_xlabel("Thời gian")
        fig.suptitle(
            "So sánh dự báo và tỷ lệ thất nghiệp thực — Giữ đầy đủ 5 seed",
            fontsize=14,
            fontweight="bold",
        )
        slug = (
            model_name.lower()
            .replace("–", "-")
            .replace(" ", "_")
            .replace("ï", "i")
        )
        fig.savefig(output_dir / f"{index:02d}_{slug}.png", dpi=180)
        plt.close(fig)


def main() -> None:
    output_dir = Path("results/forecast-visualizations/five-seed-comparison")
    output_dir.mkdir(parents=True, exist_ok=True)
    forecasts = load_forecasts()
    save_combined(forecasts, output_dir)
    save_individual(forecasts, output_dir)
    print(output_dir.resolve())


if __name__ == "__main__":
    main()
