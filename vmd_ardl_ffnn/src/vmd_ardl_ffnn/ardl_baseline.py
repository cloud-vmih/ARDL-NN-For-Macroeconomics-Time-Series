"""Standalone statsmodels ARDL baseline with rolling one-step evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.ardl import ARDL, ardl_select_order

from .artifacts import write_csv
from .config import ExperimentConfig
from .experiment import VMDARDLFFNNExperiment
from .metrics import evaluate_forecast


ARDL_PIPELINE = "ardl"
ARDL_MODEL = "Statsmodels_ARDL"


def _log(message: str) -> None:
    print(f"[vmd_ardl_ffnn][ardl] {message}", flush=True)


def _fit_selected(
    history: pd.DataFrame,
    *,
    target: str,
    features: list[str],
    ar_lags: list[int] | None,
    dl_lags: dict[str, list[int]],
    trend: str,
):
    selected_features = [feature for feature in features if feature in dl_lags]
    return ARDL(
        history[target],
        lags=ar_lags,
        exog=history[selected_features] if selected_features else None,
        order=dl_lags if selected_features else None,
        trend=trend,
        causal=True,
        missing="raise",
    ).fit()


def _rolling_forecast(
    data: pd.DataFrame,
    dates: pd.Index,
    *,
    target: str,
    features: list[str],
    ar_lags: list[int] | None,
    dl_lags: dict[str, list[int]],
    trend: str,
    split: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for number, date in enumerate(dates, start=1):
        location = data.index.get_loc(date)
        history = data.iloc[:location]
        fitted = _fit_selected(
            history,
            target=target,
            features=features,
            ar_lags=ar_lags,
            dl_lags=dl_lags,
            trend=trend,
        )
        selected_features = [feature for feature in features if feature in dl_lags]
        exog_oos = (
            data.loc[[date], selected_features] if selected_features else None
        )
        predicted = fitted.predict(
            start=len(history),
            end=len(history),
            dynamic=False,
            exog_oos=exog_oos,
        )
        rows.append(
            {
                "date": pd.Timestamp(date),
                "split": split,
                "actual_raw_transformed": float(data.at[date, target]),
                "predicted_raw_transformed": float(np.asarray(predicted)[0]),
            }
        )
        if number % 12 == 0 or number == len(dates):
            _log(f"{split}: completed {number}/{len(dates)} forecast origins.")
    return pd.DataFrame(rows)


def _metric_frame(forecasts: pd.DataFrame, target: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for split, group in forecasts.groupby("split", sort=False):
        rows.append(
            {
                "model": ARDL_MODEL,
                "pipeline": ARDL_PIPELINE,
                "target": target,
                "split": split,
                "scale": "level",
                **evaluate_forecast(group["actual"], group["predicted"]),
            }
        )
    return pd.DataFrame(rows)


def run_ardl_pipeline(
    csv_path: str | Path,
    config: ExperimentConfig,
) -> dict[str, pd.DataFrame]:
    """Select an ARDL order on train only and refit at every forecast origin."""
    experiment = VMDARDLFFNNExperiment(config)
    raw = experiment.load_data(csv_path)
    base_train, base_validation, base_test = experiment.split_raw_data(raw)
    transformed = experiment._apply_stationarity_transform(raw, base_train)
    train = transformed.loc[transformed.index.intersection(base_train.index)].copy()
    validation_dates = transformed.index.intersection(base_validation.index)
    test_dates = transformed.index.intersection(base_test.index)
    features = list(config.data.features)

    _log(
        "Selecting train-only statsmodels ARDL order "
        f"(max target lag={config.ardl.max_target_lag}, "
        f"max exogenous lag={config.ardl.max_exog_lag})."
    )
    selected = ardl_select_order(
        endog=train[config.data.target],
        maxlag=int(config.ardl.max_target_lag),
        exog=train[features],
        maxorder=int(config.ardl.max_exog_lag),
        ic=config.ardl.ic.lower(),
        trend=config.ardl.trend,
        causal=True,
        glob=False,
    )
    ar_lags = (
        [int(value) for value in selected.model.ar_lags]
        if selected.model.ar_lags is not None
        else None
    )
    dl_lags = {
        str(feature): [int(value) for value in lags]
        for feature, lags in selected.model.dl_lags.items()
    }
    selected_fit = _fit_selected(
        train,
        target=config.data.target,
        features=features,
        ar_lags=ar_lags,
        dl_lags=dl_lags,
        trend=config.ardl.trend,
    )
    selected_order = pd.DataFrame(
        [
            {
                "selection_scope": "train_only",
                "selection_library": "statsmodels.tsa.ardl.ardl_select_order",
                "criterion": config.ardl.ic.lower(),
                "criterion_value": float(getattr(selected_fit, config.ardl.ic.lower())),
                "trend": config.ardl.trend,
                "causal": True,
                "target_lags": tuple(ar_lags or ()),
                "exogenous_lags": dl_lags,
                "max_target_lag": int(config.ardl.max_target_lag),
                "max_exogenous_lag": int(config.ardl.max_exog_lag),
                "nobs": int(selected_fit.nobs),
            }
        ]
    )

    validation = _rolling_forecast(
        transformed,
        validation_dates,
        target=config.data.target,
        features=features,
        ar_lags=ar_lags,
        dl_lags=dl_lags,
        trend=config.ardl.trend,
        split="validation",
    )
    test = _rolling_forecast(
        transformed,
        test_dates,
        target=config.data.target,
        features=features,
        ar_lags=ar_lags,
        dl_lags=dl_lags,
        trend=config.ardl.trend,
        split="test",
    )
    forecasts = pd.concat([validation, test], ignore_index=True)
    forecasts["actual"], forecasts["predicted"] = experiment._to_level(
        forecasts,
        "actual_raw_transformed",
        "predicted_raw_transformed",
    )
    forecasts["pipeline"] = ARDL_PIPELINE
    forecasts["scale"] = "level"
    forecasts["forecast_protocol"] = config.forecast_protocol
    metrics = _metric_frame(forecasts, config.data.target)

    final_history = transformed.loc[: validation_dates[-1]]
    final_fit = _fit_selected(
        final_history,
        target=config.data.target,
        features=features,
        ar_lags=ar_lags,
        dl_lags=dl_lags,
        trend=config.ardl.trend,
    )
    coefficients = pd.DataFrame(
        {
            "term": final_fit.params.index.astype(str),
            "coefficient": final_fit.params.to_numpy(float),
            "std_error": final_fit.bse.to_numpy(float),
            "p_value": final_fit.pvalues.to_numpy(float),
        }
    )

    output_dir = Path(config.output_dir)
    write_csv(forecasts, output_dir / "forecasts.csv")
    write_csv(metrics, output_dir / "metrics.csv")
    write_csv(selected_order, output_dir / "selected_order.csv")
    write_csv(coefficients, output_dir / "coefficients_train_validation.csv")
    write_csv(
        experiment.stationarity_screen_,
        output_dir / "stationarity_screen_train_only.csv",
    )
    return {
        "forecasts": forecasts,
        "metrics": metrics,
        "selected_order": selected_order,
        "coefficients": coefficients,
        "stationarity_screen": experiment.stationarity_screen_,
    }
