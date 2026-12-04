from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vmd_ardl_ffnn.advanced_arguments import parse_args
from vmd_ardl_ffnn.dataset_profiles import (
    CPI_FORECAST_FEATURES,
    CPI_FORECAST_TARGET,
    build_cpi_ardl_profile,
)


def _write_cpi_panel(path: Path) -> None:
    dates = pd.date_range("1995-01-01", "2024-12-01", freq="MS")
    frame = pd.DataFrame({"date": dates, CPI_FORECAST_TARGET: np.sin(np.arange(360))})
    for number, feature in enumerate(CPI_FORECAST_FEATURES, start=1):
        frame[feature] = number + np.arange(360, dtype=float) / 100.0
    frame.to_csv(path, index=False)


def test_cpi_ardl_profile_has_expected_schema(tmp_path: Path) -> None:
    csv_path = tmp_path / "cpi_forecast_selected_variables.csv"
    _write_cpi_panel(csv_path)

    config, metadata = build_cpi_ardl_profile(csv_path, tmp_path / "results")

    assert config.data.target == CPI_FORECAST_TARGET
    assert config.data.features == CPI_FORECAST_FEATURES
    assert config.data.log_transform is False
    assert config.ardl.causal is True
    assert config.ardl.max_target_lag == 6
    assert config.ardl.max_exog_lag == 2
    assert metadata["dataset_profile"] == "cpi-forecast"
    assert metadata["row_count"] == 360


def test_ardl_cli_requires_cpi_profile() -> None:
    args = parse_args(
        [
            "--pipeline",
            "ardl",
            "--dataset-profile",
            "cpi-forecast",
            "--data",
            "cpi_forecast_selected_variables.csv",
        ]
    )
    assert args.pipeline == "ardl"

    with pytest.raises(SystemExit):
        parse_args(["--pipeline", "ardl", "--data", "other.csv"])


def test_cpi_profile_rejects_missing_month(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    _write_cpi_panel(csv_path)
    frame = pd.read_csv(csv_path).iloc[:-1]
    frame.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="every month"):
        build_cpi_ardl_profile(csv_path, tmp_path / "results")
