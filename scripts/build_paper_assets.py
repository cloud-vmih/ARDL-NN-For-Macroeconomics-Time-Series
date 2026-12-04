#!/usr/bin/env python3
"""Build traceable paper tables, figures, and forecast-comparison statistics."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "cpi-ardl-ffnn-benchmark-01"
ADDED = ROOT / "results/cpi-paper-additions/cpi-rank1-sarimax-01"
PAPER = ROOT / "paper"
FIGURES = PAPER / "figures"
TABLES = PAPER / "tables"
PIPELINE_NAMES = {
    "ardl_ffnn_no_vmd": "ARDL--FFNN",
    "lstm": "LSTM",
    "varnn": "VAR--NN",
    "ardl": "ARDL",
}


def _metric_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    test = metrics.loc[metrics["split"].eq("test")].copy()
    rows = []
    for pipeline, group in test.groupby("pipeline", sort=False):
        per_config = group.groupby("configuration_id")[["RMSE", "MAE", "MAPE", "R2", "Directional_Accuracy"]].mean()
        row = {"model": PIPELINE_NAMES[pipeline], "n_configurations": len(per_config)}
        row.update(per_config.mean().to_dict())
        rows.append(row)
    sarimax = pd.read_csv(ADDED / "sarimax/metrics.csv").set_index("split").loc["test"]
    rows.append({"model": "SARIMAX", "n_configurations": 1, **{name: sarimax[name] for name in ("RMSE", "MAE", "MAPE", "R2", "Directional_Accuracy")}})
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


def _origin_losses(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    test = forecasts.loc[forecasts["split"].eq("test")].copy()
    test["squared_error"] = (test["actual"] - test["predicted"]) ** 2
    losses = test.groupby(["pipeline", "date"])["squared_error"].mean().unstack(0)
    actual = test.groupby("date")["actual"].first()
    sarimax = pd.read_csv(ADDED / "sarimax/forecasts.csv")
    sarimax = sarimax.loc[sarimax["split"].eq("test")].set_index("date")
    losses["sarimax"] = (sarimax["actual"] - sarimax["predicted"]) ** 2
    return losses.sort_index(), actual.sort_index()


def _hln(loss_diff: np.ndarray) -> tuple[float, float]:
    # One-step forecasts: DM long-run variance reduces to the sample variance.
    values = np.asarray(loss_diff, dtype=float)
    n = len(values)
    dm = values.mean() / np.sqrt(values.var(ddof=1) / n)
    hln = dm * np.sqrt((n - 1) / n)
    return float(hln), float(2 * stats.t.sf(abs(hln), df=n - 1))


def _circular_block_ci(a: np.ndarray, b: np.ndarray, *, seed: int = 20261105) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n, block, draws = len(a), 7, 20_000
    values = np.empty(draws)
    offsets = np.arange(block)
    blocks = int(np.ceil(n / block))
    for i in range(draws):
        starts = rng.integers(0, n, size=blocks)
        indices = ((starts[:, None] + offsets) % n).reshape(-1)[:n]
        values[i] = np.sqrt(a[indices].mean()) - np.sqrt(b[indices].mean())
    return tuple(float(value) for value in np.quantile(values, [0.025, 0.975]))


def _forecast_tests(losses: pd.DataFrame) -> pd.DataFrame:
    proposed = losses["ardl_ffnn_no_vmd"].to_numpy()
    rows = []
    for pipeline in ("lstm", "ardl", "sarimax", "varnn"):
        comparator = losses[pipeline].to_numpy()
        statistic, p_value = _hln(proposed - comparator)
        ci_low, ci_high = _circular_block_ci(proposed, comparator)
        rows.append({
            "comparison": f"ARDL--FFNN vs {PIPELINE_NAMES.get(pipeline, 'SARIMAX')}",
            "ardl_ffnn_rmse": np.sqrt(proposed.mean()),
            "comparator_rmse": np.sqrt(comparator.mean()),
            "rmse_difference": np.sqrt(proposed.mean()) - np.sqrt(comparator.mean()),
            "hln_statistic": statistic,
            "two_sided_p": p_value,
            "bootstrap_95_low": ci_low,
            "bootstrap_95_high": ci_high,
            "block_length": 7,
            "bootstrap_draws": 20_000,
        })
    return pd.DataFrame(rows)


def _rank_stability(metrics: pd.DataFrame) -> pd.DataFrame:
    proposed = metrics.loc[metrics["pipeline"].eq("ardl_ffnn_no_vmd")]
    per = proposed.groupby(["configuration_id", "split"])["RMSE"].mean().unstack()
    rho, p_value = stats.spearmanr(per["validation"], per["test"])
    tau, tau_p = stats.kendalltau(per["validation"], per["test"])
    return pd.DataFrame([{"n_configurations": len(per), "spearman_rho": rho, "spearman_p": p_value, "kendall_tau": tau, "kendall_p": tau_p}])


def _plot_heatmaps(metrics: pd.DataFrame) -> None:
    neural = metrics.loc[metrics["split"].eq("test") & metrics["pipeline"].isin(["ardl_ffnn_no_vmd", "lstm", "varnn"])].copy()
    extracted = neural["configuration_id"].str.extract(r"h(?P<width>\d+)_tanh_lr(?P<lr>.+)")
    neural["width"] = extracted["width"].astype(int)
    neural["lr"] = extracted["lr"].str.replace("p", ".", regex=False).astype(float)
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.25), constrained_layout=True)
    for axis, pipeline in zip(axes, ("ardl_ffnn_no_vmd", "lstm", "varnn")):
        table = neural.loc[neural["pipeline"].eq(pipeline)].groupby(["width", "lr"])["RMSE"].mean().unstack()
        image = axis.imshow(table.to_numpy(), cmap="viridis_r", vmin=.50, vmax=.68, aspect="auto")
        axis.set_title(PIPELINE_NAMES[pipeline], fontsize=9)
        axis.set_xticks(range(len(table.columns)), [f"{v:g}" for v in table.columns], fontsize=7)
        axis.set_yticks(range(len(table.index)), table.index, fontsize=7)
        axis.set_xlabel("Learning rate", fontsize=8)
        for i in range(len(table.index)):
            for j in range(len(table.columns)):
                value = table.iloc[i, j]
                axis.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7, color="white" if value > .57 else "black")
    axes[0].set_ylabel("Hidden units", fontsize=8)
    fig.colorbar(image, ax=axes, shrink=.85, label="Mean test RMSE")
    fig.savefig(FIGURES / "configuration_heatmaps.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "configuration_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_rank_stability(metrics: pd.DataFrame) -> None:
    proposed = metrics.loc[metrics["pipeline"].eq("ardl_ffnn_no_vmd")]
    per = proposed.groupby(["configuration_id", "split"])["RMSE"].mean().unstack()
    fig, axis = plt.subplots(figsize=(3.35, 2.45), constrained_layout=True)
    axis.scatter(per["validation"], per["test"], color="#005f99", s=28)
    for label, row in per.iterrows():
        short = label.replace("_tanh_", "/").replace("lr", "")
        axis.annotate(short, (row["validation"], row["test"]), xytext=(3, 2), textcoords="offset points", fontsize=6)
    axis.set_xlabel("Validation RMSE")
    axis.set_ylabel("Test RMSE")
    axis.grid(alpha=.25)
    fig.savefig(FIGURES / "validation_test_stability.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "validation_test_stability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_forecasts(forecasts: pd.DataFrame) -> None:
    selected = {"ardl_ffnn_no_vmd": "h64_tanh_lr0p003", "lstm": "h64_tanh_lr0p001", "varnn": "h32_tanh_lr0p003", "ardl": "hqic"}
    test = forecasts.loc[forecasts["split"].eq("test")].copy()
    fig, axis = plt.subplots(figsize=(7.15, 2.45), constrained_layout=True)
    actual = test.groupby("date")["actual"].first()
    dates = pd.to_datetime(actual.index)
    axis.plot(dates, actual, color="black", linewidth=1.25, label="Actual")
    colors = {"ardl_ffnn_no_vmd": "#0072B2", "lstm": "#009E73", "varnn": "#CC79A7", "ardl": "#D55E00"}
    for pipeline, configuration in selected.items():
        group = test.loc[test["pipeline"].eq(pipeline) & test["configuration_id"].eq(configuration)]
        mean = group.groupby("date")["predicted"].mean()
        axis.plot(pd.to_datetime(mean.index), mean, linewidth=.9, label=PIPELINE_NAMES[pipeline], color=colors[pipeline])
    sarimax = pd.read_csv(ADDED / "sarimax/forecasts.csv")
    sarimax = sarimax.loc[sarimax["split"].eq("test")]
    axis.plot(pd.to_datetime(sarimax["date"]), sarimax["predicted"], linewidth=.9, label="SARIMAX", color="#E69F00")
    axis.axvspan(pd.Timestamp("2020-07-01"), pd.Timestamp("2021-12-01"), color="grey", alpha=.08)
    axis.set_ylabel("Monthly CPI inflation")
    axis.legend(ncol=3, fontsize=7, frameon=False)
    axis.grid(alpha=.2)
    fig.savefig(FIGURES / "selected_test_forecasts.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "selected_test_forecasts.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_cpi_chronology() -> None:
    frame = pd.read_csv(ROOT / "cpi_forecast_selected_variables.csv", parse_dates=["date"])
    fig, axis = plt.subplots(figsize=(7.15, 2.25), constrained_layout=True)
    axis.axvspan(frame["date"].iloc[0], pd.Timestamp("2015-11-01"), color="#56B4E9", alpha=.11, label="Train")
    axis.axvspan(pd.Timestamp("2015-12-01"), pd.Timestamp("2020-06-01"), color="#E69F00", alpha=.12, label="Validation")
    axis.axvspan(pd.Timestamp("2020-07-01"), frame["date"].iloc[-1], color="#D55E00", alpha=.10, label="Test")
    axis.plot(frame["date"], frame["cpi_mom_inflation"], color="black", linewidth=.85, label="CPI inflation")
    axis.axvline(pd.Timestamp("2015-12-01"), color="grey", linewidth=.7, linestyle="--")
    axis.axvline(pd.Timestamp("2020-07-01"), color="grey", linewidth=.7, linestyle="--")
    axis.set_ylabel("Monthly CPI inflation")
    axis.set_xlabel("Date")
    axis.grid(axis="y", alpha=.2)
    handles, labels = axis.get_legend_handles_labels()
    order = [3, 0, 1, 2]
    axis.legend([handles[i] for i in order], [labels[i] for i in order], ncol=4, fontsize=7, frameon=False, loc="upper left")
    fig.savefig(FIGURES / "cpi_chronological_splits.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "cpi_chronological_splits.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(BENCH / "all_config_seed_metrics.csv")
    forecasts = pd.read_csv(BENCH / "all_config_forecasts.csv")
    summary = _metric_summary(metrics)
    losses, _ = _origin_losses(forecasts)
    summary.to_csv(TABLES / "overall_accuracy.csv", index=False)
    _forecast_tests(losses).to_csv(TABLES / "forecast_comparison_tests.csv", index=False)
    _rank_stability(metrics).to_csv(TABLES / "rank_stability.csv", index=False)
    proposed = metrics.loc[metrics["pipeline"].eq("ardl_ffnn_no_vmd") & metrics["split"].eq("test")]
    proposed.groupby("configuration_id")[["RMSE", "MAE", "R2", "Directional_Accuracy"]].agg(["mean", "std"]).to_csv(TABLES / "ardl_ffnn_configurations.csv")
    _plot_heatmaps(metrics)
    _plot_rank_stability(metrics)
    _plot_forecasts(forecasts)
    _plot_cpi_chronology()
    print(summary.to_string(index=False))
    print(_forecast_tests(losses).to_string(index=False))
    print(_rank_stability(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
