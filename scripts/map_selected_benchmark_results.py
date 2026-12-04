"""Join validation-selected configurations to their held-out test metrics."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    selected = pd.read_csv(args.run_dir / "selected_configurations.csv")
    metrics = pd.read_csv(args.run_dir / "all_config_seed_metrics.csv")
    keys = ["pipeline", "configuration_id"]
    if selected.pipeline.duplicated().any():
        raise ValueError("Expected exactly one selected configuration per pipeline")
    test = metrics.loc[metrics.split.eq("test")].merge(selected[keys], on=keys, validate="many_to_one")
    names = ["MSE", "RMSE", "MAE", "MAPE", "R2", "Directional_Accuracy"]
    grouped = test.groupby(keys, dropna=False)
    means = grouped[names].mean().add_prefix("test_").reset_index()
    sds = grouped[names].std(ddof=1).add_prefix("test_").add_suffix("_sd").reset_index()
    counts = grouped.size().rename("test_run_count").reset_index()
    validation = selected.drop(columns="split").rename(columns={n: f"validation_{n}" for n in names})
    mapping = validation.merge(means, on=keys, validate="one_to_one").merge(sds, on=keys, validate="one_to_one").merge(counts, on=keys, validate="one_to_one")
    if len(mapping) != len(selected):
        raise ValueError("Missing test results for a selected configuration")
    mapping.to_csv(args.run_dir / "selected_validation_test_comparison.csv", index=False)
    test.to_csv(args.run_dir / "selected_test_seed_metrics.csv", index=False)
    print(mapping[[*keys, "validation_MSE", "validation_RMSE", "test_MSE", "test_RMSE", "test_RMSE_sd", "test_MAE", "test_run_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
