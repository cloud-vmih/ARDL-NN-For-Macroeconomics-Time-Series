"""Append validation-selected rank-1 results to the current benchmark table."""
import argparse
import json

from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--rank1', type=Path, required=True)
    args = parser.parse_args()
    base = pd.read_csv(args.benchmark / 'selected_validation_test_comparison.csv')
    summary = json.loads((args.rank1 / 'summary.json').read_text())
    selection = pd.read_csv(args.rank1 / 'configuration_selection.csv')
    winner = selection.sort_values(['mean_val_RMSE', 'sd_val_RMSE', 'hidden_units', 'learning_rate']).iloc[0].configuration_id
    assert winner == summary['selected_configuration']
    val = pd.read_csv(args.rank1 / 'validation_seed_metrics.csv')
    val = val[val.configuration_id.eq(winner)]
    test = pd.read_csv(args.rank1 / 'selected_configuration_test_seed_metrics.csv')
    assert set(test.configuration_id) == {winner}
    forecast = pd.read_csv(args.rank1 / 'all_configuration_test_forecasts.csv')
    forecast = forecast[forecast.configuration_id.eq(winner)]
    benchmark_forecast = pd.read_csv(args.benchmark / 'benchmark_forecasts_comparison.csv')
    reference = benchmark_forecast[benchmark_forecast.split.eq('test')].groupby('date').actual.first().sort_index()
    for seed, group in forecast.groupby('seed'):
        actual = group.set_index('date').actual.sort_index()
        assert actual.index.equals(reference.index) and np.allclose(actual, reference)
    expected_seeds = set(benchmark_forecast.seed.dropna().astype(int))
    assert set(test.seed) == set(val.seed) == expected_seeds
    row = {'pipeline': 'ardl_rank1_ffnn', 'configuration_id': winner, 'test_run_count': len(test)}
    for metric in ('MSE', 'RMSE', 'MAE', 'MAPE', 'R2', 'Directional_Accuracy'):
        row[f'validation_{metric}'] = val[f'Val {metric}'].mean()
        row[f'test_{metric}'] = test[metric].mean()
        row[f'test_{metric}_sd'] = test[metric].std(ddof=1)
    combined = pd.concat([base[base.pipeline.ne('ardl_rank1_ffnn')], pd.DataFrame([row])], ignore_index=True)
    combined = combined.sort_values('test_RMSE').reset_index(drop=True)
    output = args.benchmark / 'selected_validation_test_comparison_with_rank1.csv'
    combined.to_csv(output, index=False)
    print(combined[['pipeline','configuration_id','validation_RMSE','test_MSE','test_RMSE','test_RMSE_sd','test_MAE']].to_string(index=False))
    print(output)


if __name__ == '__main__':
    main()
