#!/usr/bin/env python3
"""Run the CPI rank-1 ARDL-screened FFNN ablation and matched SARIMAX.

This runner is deliberately independent of the legacy VMD workflows.  It
reconstructs the fixed CPI panel and transformations documented by
``cpi-ardl-ffnn-benchmark-01`` and writes auditable, paper-facing artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from vmd_ardl_ffnn.features import LagSpec, build_lagged_design
from vmd_ardl_ffnn.metrics import evaluate_forecast
from vmd_ardl_ffnn.models.sarimax import SARIMAXConfig, fit_predict_sarimax


TARGET = "cpi_mom_inflation"
FEATURES = ("broad_money", "wti", "policy_rate", "USDVND")
SEEDS = (7, 42, 123, 2024, 2025)
HIDDEN_UNITS = (16, 32, 64)
LEARNING_RATES = (0.0003, 0.001, 0.003)
TRAIN_RAW_END = 251
VALIDATION_RAW_END = 306
RANK1_SPEC = LagSpec(
    target_lags=(1, 2, 3, 4, 5, 6),
    exog_lags={
        "broad_money": (1, 2),
        "wti": (1,),
        "policy_rate": (1, 2, 3),
        "USDVND": (1, 2, 3, 4, 5),
    },
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_transformed_panel(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    raw = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    required = (TARGET, *FEATURES)
    missing = [name for name in required if name not in raw]
    if missing:
        raise ValueError(f"Missing CPI columns: {missing}")
    if len(raw) != 360 or not raw.index.is_monotonic_increasing:
        raise ValueError("Expected the audited 360-row chronological CPI dataset.")
    panel = raw.loc[:, required].astype(float).copy()
    for name in ("broad_money", "wti", "USDVND"):
        panel[name] = panel[name].diff()
    panel = panel.iloc[1:].copy()
    if not np.isfinite(panel.to_numpy()).all():
        raise ValueError("Transformed CPI panel contains missing/nonfinite values.")
    audit = {
        "source_path": str(path.resolve()),
        "source_sha256": _sha256(path),
        "raw_rows": len(raw),
        "transformed_rows": len(panel),
        "raw_start": str(raw.index[0].date()),
        "raw_end": str(raw.index[-1].date()),
        "target": TARGET,
        "features": list(FEATURES),
        "train_locked_transformations": {
            TARGET: "level",
            "broad_money": "first_difference",
            "wti": "first_difference",
            "policy_rate": "level",
            "USDVND": "first_difference",
        },
    }
    return panel, audit


def _split_dates(panel: pd.DataFrame) -> tuple[pd.Index, pd.Index, pd.Index]:
    # One raw row is lost to differencing: 251/55/54 becomes 250/55/54.
    return panel.index[:250], panel.index[250:305], panel.index[305:]


def _scale_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, MinMaxScaler]]:
    train_dates, _, _ = _split_dates(panel)
    scalers = {
        name: MinMaxScaler(feature_range=(-1.0, 1.0)).fit(panel.loc[train_dates, [name]])
        for name in (TARGET, *FEATURES)
    }
    scaled = panel.copy()
    for name, scaler in scalers.items():
        scaled[name] = scaler.transform(panel[[name]]).reshape(-1)
    return scaled, scalers


def _design_arrays(panel: pd.DataFrame):
    scaled, scalers = _scale_panel(panel)
    design = build_lagged_design(scaled, TARGET, RANK1_SPEC)
    train_dates, val_dates, test_dates = _split_dates(panel)
    x_columns = [name for name in design if name != TARGET]

    def take(dates: pd.Index):
        subset = design.loc[design.index.intersection(dates)]
        return (
            subset[x_columns].to_numpy(np.float32),
            subset[TARGET].to_numpy(np.float32),
            subset.index,
        )

    x_train, y_train, train_index = take(train_dates)
    x_val, y_val, val_index = take(val_dates)
    x_test, y_test, test_index = take(test_dates)
    if (len(x_train), len(x_val), len(x_test)) != (244, 55, 54):
        raise ValueError("Unexpected rank-1 supervised split sizes.")
    return (x_train, y_train, train_index), (x_val, y_val, val_index), (x_test, y_test, test_index), scalers[TARGET]


def _inverse_target(scaler: MinMaxScaler, values: np.ndarray) -> np.ndarray:
    return scaler.inverse_transform(np.asarray(values).reshape(-1, 1)).reshape(-1)


def _new_model(tf, width: int, learning_rate: float, n_inputs: int):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_inputs,)),
        tf.keras.layers.Dense(width, activation="tanh"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    return model


def run_rank1(panel: pd.DataFrame, output: Path, *, hidden_units=HIDDEN_UNITS,
              learning_rates=LEARNING_RATES, seeds=SEEDS) -> dict[str, object]:
    # Import only for this experiment, so --only sarimax does not initialize CUDA.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    output.mkdir(parents=True, exist_ok=True)
    train, validation, test, target_scaler = _design_arrays(panel)
    x_train, y_train, _ = train
    x_val, y_val, val_dates = validation
    x_test, y_test, test_dates = test
    actual_val = _inverse_target(target_scaler, y_val)
    actual_test = _inverse_target(target_scaler, y_test)
    validation_rows: list[dict[str, object]] = []
    forecast_rows: list[dict[str, object]] = []
    started = time.perf_counter()

    for width, learning_rate in product(hidden_units, learning_rates):
        config_id = f"h{width}_tanh_lr{str(learning_rate).replace('.', 'p')}"
        for seed in seeds:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = _new_model(tf, width, learning_rate, x_train.shape[1])
            early_stop = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=12, min_delta=1e-5, restore_best_weights=True
            )
            history = model.fit(
                x_train, y_train,
                validation_data=(x_val, y_val),
                epochs=100, batch_size=32, shuffle=True,
                callbacks=[early_stop], verbose=0,
            )
            best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
            predicted_val = _inverse_target(target_scaler, model.predict(x_val, verbose=0).reshape(-1))
            metrics = evaluate_forecast(actual_val, predicted_val)
            validation_rows.append({
                "configuration_id": config_id, "hidden_units": width,
                "learning_rate": learning_rate, "seed": seed,
                "epochs_trained": len(history.history["loss"]), "best_epoch": best_epoch,
                **{f"Val {key}": value for key, value in metrics.items()},
            })

            # Benchmark policy: fresh initialization, train on train+validation for
            # exactly the validation-selected epoch count, with frozen scalers.
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            refit = _new_model(tf, width, learning_rate, x_train.shape[1])
            refit.fit(
                np.vstack([x_train, x_val]), np.concatenate([y_train, y_val]),
                epochs=best_epoch, batch_size=32, shuffle=True, verbose=0,
            )
            predicted_test = _inverse_target(target_scaler, refit.predict(x_test, verbose=0).reshape(-1))
            for date, actual, predicted in zip(test_dates, actual_test, predicted_test):
                forecast_rows.append({
                    "date": date, "split": "test", "actual": actual,
                    "predicted": predicted, "seed": seed,
                    "configuration_id": config_id, "pipeline": "ardl_rank1_ffnn",
                })
            print(f"[rank1] {config_id} seed={seed} val_RMSE={metrics['RMSE']:.6f} epoch={best_epoch}", flush=True)

    validation_frame = pd.DataFrame(validation_rows)
    summary = (
        validation_frame.groupby(["configuration_id", "hidden_units", "learning_rate"], as_index=False)
        .agg(mean_val_RMSE=("Val RMSE", "mean"), sd_val_RMSE=("Val RMSE", "std"))
        .sort_values(["mean_val_RMSE", "sd_val_RMSE", "hidden_units", "learning_rate"])
        .reset_index(drop=True)
    )
    summary.insert(0, "validation_rank", np.arange(1, len(summary) + 1))
    selected = str(summary.iloc[0]["configuration_id"])
    forecasts = pd.DataFrame(forecast_rows)
    selected_forecasts = forecasts.loc[forecasts["configuration_id"].eq(selected)].copy()
    metric_rows = []
    for seed, group in selected_forecasts.groupby("seed"):
        metric_rows.append({"configuration_id": selected, "seed": seed, **evaluate_forecast(group["actual"], group["predicted"])})
    seed_metrics = pd.DataFrame(metric_rows)
    aggregate = {
        "selected_configuration": selected,
        "selection_mean_validation_RMSE": float(summary.iloc[0]["mean_val_RMSE"]),
        "mean_test_RMSE": float(seed_metrics["RMSE"].mean()),
        "sd_test_RMSE": float(seed_metrics["RMSE"].std(ddof=1)),
        "elapsed_seconds": time.perf_counter() - started,
        "selection_fits": len(hidden_units) * len(learning_rates) * len(seeds),
        "refit_fits": len(hidden_units) * len(learning_rates) * len(seeds),
        "hidden_units": list(hidden_units),
        "learning_rates": list(learning_rates),
        "seeds": list(seeds),
    }
    validation_frame.to_csv(output / "validation_seed_metrics.csv", index=False)
    summary.to_csv(output / "configuration_selection.csv", index=False)
    forecasts.to_csv(output / "all_configuration_test_forecasts.csv", index=False)
    seed_metrics.to_csv(output / "selected_configuration_test_seed_metrics.csv", index=False)
    (output / "rank1_lag_spec.json").write_text(json.dumps({"label": RANK1_SPEC.label, "target_lags": RANK1_SPEC.target_lags, "exog_lags": RANK1_SPEC.exog_lags}, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return aggregate


def run_sarimax(panel: pd.DataFrame, output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    config = SARIMAXConfig()
    train_end, validation_end = 250, 305
    rows, predictions = [], {}
    for order, seasonal in product(config.order_grid, config.seasonal_order_grid):
        row = {"order": str(order), "seasonal_order": str(seasonal), "status": "failed", "converged": False}
        try:
            pred, aic, converged, iterations = fit_predict_sarimax(
                panel, target=TARGET, features=FEATURES, fit_end=train_end,
                prediction_start=train_end, prediction_end=validation_end,
                order=order, seasonal_order=seasonal, config=config,
            )
            scores = evaluate_forecast(panel[TARGET].iloc[train_end:validation_end], pred)
            row.update({"status": "success", "converged": converged, "aic": aic, "iterations": iterations, **{f"Val {k}": v for k, v in scores.items()}})
            predictions[(order, seasonal)] = pred
        except (ValueError, np.linalg.LinAlgError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        print(f"[sarimax] {order} x {seasonal}: {row['status']}", flush=True)
    search = pd.DataFrame(rows)
    eligible = search.loc[search["status"].eq("success") & search["converged"].astype(bool)].sort_values(["Val RMSE", "Val MAE", "aic"])
    if eligible.empty:
        search.to_csv(output / "validation_search.csv", index=False)
        raise RuntimeError("No converged SARIMAX validation candidate.")
    selected = eligible.iloc[0]
    order = tuple(int(v) for v in selected["order"].strip("()").split(","))
    seasonal = tuple(int(v) for v in selected["seasonal_order"].strip("()").split(","))
    test_pred, refit_aic, refit_converged, refit_iterations = fit_predict_sarimax(
        panel, target=TARGET, features=FEATURES, fit_end=validation_end,
        prediction_start=validation_end, prediction_end=len(panel),
        order=order, seasonal_order=seasonal, config=config,
    )
    val_pred = predictions[(order, seasonal)]
    forecast = pd.concat([
        pd.DataFrame({"date": panel.index[train_end:validation_end], "split": "validation", "actual": panel[TARGET].iloc[train_end:validation_end].to_numpy(), "predicted": val_pred}),
        pd.DataFrame({"date": panel.index[validation_end:], "split": "test", "actual": panel[TARGET].iloc[validation_end:].to_numpy(), "predicted": test_pred}),
    ], ignore_index=True)
    metrics = pd.DataFrame([{"split": split, **evaluate_forecast(group["actual"], group["predicted"])} for split, group in forecast.groupby("split", sort=False)])
    result = {"order": order, "seasonal_order": seasonal, "exog_lag": 1, "validation_RMSE": float(selected["Val RMSE"]), "test_RMSE": float(metrics.loc[metrics["split"].eq("test"), "RMSE"].iloc[0]), "refit_aic": refit_aic, "refit_converged": refit_converged, "refit_iterations": refit_iterations}
    search.to_csv(output / "validation_search.csv", index=False)
    forecast.to_csv(output / "forecasts.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("cpi_forecast_selected_variables.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/cpi-paper-additions/cpi-rank1-sarimax-01"))
    parser.add_argument("--only", choices=("all", "rank1", "sarimax"), default="all")
    parser.add_argument("--hidden-units", nargs="+", type=int, default=HIDDEN_UNITS)
    parser.add_argument("--learning-rates", nargs="+", type=float, default=LEARNING_RATES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    if any(n < 1 for n in args.hidden_units) or any(lr <= 0 for lr in args.learning_rates):
        parser.error("Hidden units and learning rates must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    panel, audit = load_transformed_panel(args.data)
    audit.update({"python": platform.python_version(), "rank1_lag_source": "cpi-ardl-ffnn-benchmark-01/ardl_orders_train_only.csv", "split_rows": {"train": 250, "validation": 55, "test": 54}})
    (args.output / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    results = {}
    if args.only in {"all", "sarimax"}:
        results["sarimax"] = run_sarimax(panel, args.output / "sarimax")
    if args.only in {"all", "rank1"}:
        results["rank1"] = run_rank1(panel, args.output / "ardl_rank1_ffnn",
            hidden_units=tuple(dict.fromkeys(args.hidden_units)),
            learning_rates=tuple(dict.fromkeys(args.learning_rates)),
            seeds=tuple(dict.fromkeys(args.seeds)))
    (args.output / "manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
