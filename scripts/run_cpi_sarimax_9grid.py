#!/usr/bin/env python3
"""Run the structurally balanced nine-configuration CPI SARIMAX grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd

from run_cpi_paper_additions import FEATURES, TARGET, load_transformed_panel
from vmd_ardl_ffnn.metrics import evaluate_forecast
from vmd_ardl_ffnn.models.sarimax import SARIMAXConfig, fit_predict_sarimax


ORDER_GRID = ((1, 0, 0), (2, 0, 0), (1, 1, 1))
SEASONAL_GRID = ((0, 0, 0, 12), (1, 0, 0, 12), (0, 1, 1, 12))
TRAIN_END = 250
VALIDATION_END = 305


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("cpi_forecast_selected_variables.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/cpi-paper-additions/cpi-sarimax-9grid-01"),
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    panel, audit = load_transformed_panel(args.data)
    config = SARIMAXConfig(order_grid=ORDER_GRID, seasonal_order_grid=SEASONAL_GRID)
    metric_rows: list[dict[str, object]] = []
    forecast_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    started = time.perf_counter()

    for model_index, (order, seasonal_order) in enumerate(
        ((order, seasonal) for order in ORDER_GRID for seasonal in SEASONAL_GRID),
        start=1,
    ):
        configuration_id = f"sarimax_{model_index:02d}"
        print(f"[{configuration_id}] order={order} seasonal={seasonal_order}", flush=True)

        val_pred, val_aic, val_converged, val_iterations = fit_predict_sarimax(
            panel,
            target=TARGET,
            features=FEATURES,
            fit_end=TRAIN_END,
            prediction_start=TRAIN_END,
            prediction_end=VALIDATION_END,
            order=order,
            seasonal_order=seasonal_order,
            config=config,
        )
        test_pred, refit_aic, refit_converged, refit_iterations = fit_predict_sarimax(
            panel,
            target=TARGET,
            features=FEATURES,
            fit_end=VALIDATION_END,
            prediction_start=VALIDATION_END,
            prediction_end=len(panel),
            order=order,
            seasonal_order=seasonal_order,
            config=config,
        )
        if not val_converged or not refit_converged:
            raise RuntimeError(
                f"{configuration_id} did not converge: validation={val_converged}, "
                f"refit={refit_converged}"
            )

        for split, start, end, predicted in (
            ("validation", TRAIN_END, VALIDATION_END, val_pred),
            ("test", VALIDATION_END, len(panel), test_pred),
        ):
            actual = panel[TARGET].iloc[start:end].to_numpy(float)
            metrics = evaluate_forecast(actual, predicted)
            metric_rows.append(
                {
                    "configuration_id": configuration_id,
                    "order": str(order),
                    "seasonal_order": str(seasonal_order),
                    "split": split,
                    **metrics,
                }
            )
            for date, observed, forecast in zip(panel.index[start:end], actual, predicted):
                forecast_rows.append(
                    {
                        "configuration_id": configuration_id,
                        "order": str(order),
                        "seasonal_order": str(seasonal_order),
                        "date": date,
                        "split": split,
                        "actual": observed,
                        "predicted": forecast,
                    }
                )
        fit_rows.append(
            {
                "configuration_id": configuration_id,
                "order": str(order),
                "seasonal_order": str(seasonal_order),
                "exog_lag": config.exog_lag,
                "trend": config.trend,
                "validation_aic": val_aic,
                "validation_converged": val_converged,
                "validation_iterations": val_iterations,
                "refit_aic": refit_aic,
                "refit_converged": refit_converged,
                "refit_iterations": refit_iterations,
            }
        )

    metrics = pd.DataFrame(metric_rows)
    forecasts = pd.DataFrame(forecast_rows)
    fits = pd.DataFrame(fit_rows)
    aggregate = (
        metrics.groupby("split", as_index=False)[
            ["RMSE", "MAE", "MAPE", "R2", "Directional_Accuracy"]
        ]
        .mean()
        .rename(columns={name: f"mean_{name}" for name in ["RMSE", "MAE", "MAPE", "R2", "Directional_Accuracy"]})
    )
    summary = {
        "grid_label": "structurally_balanced_3x3_sensitivity_grid",
        "order_grid": ORDER_GRID,
        "seasonal_order_grid": SEASONAL_GRID,
        "configuration_count": 9,
        "validation_fits": 9,
        "train_validation_refits": 9,
        "elapsed_seconds": time.perf_counter() - started,
        "test_mean_RMSE": float(aggregate.loc[aggregate["split"].eq("test"), "mean_RMSE"].iloc[0]),
        "test_mean_MAE": float(aggregate.loc[aggregate["split"].eq("test"), "mean_MAE"].iloc[0]),
    }
    metrics.to_csv(args.output / "configuration_metrics.csv", index=False)
    aggregate.to_csv(args.output / "grid_average_metrics.csv", index=False)
    forecasts.to_csv(args.output / "forecasts.csv", index=False)
    fits.to_csv(args.output / "fit_audit.csv", index=False)
    (args.output / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(aggregate.to_string(index=False), flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
