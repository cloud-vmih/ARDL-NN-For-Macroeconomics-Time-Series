"""Append the ARDL rank-1 input-sized hidden-layer variant to benchmark results."""
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wrapper', action='store_true', help='Merge wrapper with candidate-specific input-sized hidden layer')
    args = parser.parse_args()
    root = Path('results/benchmark')
    benchmark = root / 'cpi-benchmark-lr0003-5widths-5seeds-01'
    variant = root / ('cpi-ardlnn-wrapper-nodes-from-lags-01' if args.wrapper else 'cpi-ardlnn-nodes-from-lags-01')
    manifest = json.loads((variant / 'manifest.json').read_text())
    if manifest['status'] != 'success':
        raise ValueError('ARDL auto-width run is not complete')
    pipeline = 'ardlnn_wrapper_nodes_from_lags' if args.wrapper else 'ardlnn_nodes_from_lags'
    base = pd.read_csv(benchmark / 'selected_validation_test_comparison_all_variants.csv')
    metrics = pd.read_csv(variant / 'all_config_seed_metrics.csv')
    metrics = metrics[metrics.pipeline.eq(pipeline)]
    if metrics.configuration_id.nunique() != 1:
        raise ValueError('Expected one automatically sized configuration')
    config = metrics.configuration_id.iloc[0]
    forecasts = pd.read_csv(variant / 'benchmark_forecasts_comparison.csv')
    reference = pd.read_csv(benchmark / 'benchmark_forecasts_comparison.csv')
    expected_seeds = set(reference.seed.dropna())
    row = {'pipeline': pipeline, 'configuration_id': config}
    for split in ('validation', 'test'):
        members = metrics[metrics.split.eq(split)]
        if len(members) != len(expected_seeds) or set(members.seed) != expected_seeds:
            raise ValueError('Seed mismatch')
        expected = reference[reference.split.eq(split)].groupby('date').actual.first().sort_index()
        for seed in expected_seeds:
            group = forecasts[forecasts.pipeline.eq(pipeline) & forecasts.split.eq(split) & forecasts.seed.eq(seed)]
            actual = group.set_index('date').actual.sort_index()
            if not actual.index.equals(expected.index) or not np.allclose(actual, expected):
                raise ValueError(f'Forecast dates or actuals differ: {split}/{seed}')
        for metric in ('MSE','RMSE','MAE','MAPE','R2','Directional_Accuracy'):
            row[f'{split}_{metric}'] = members[metric].mean()
            if split == 'test':
                row[f'test_{metric}_sd'] = members[metric].std(ddof=1)
        if split == 'test':
            row['test_run_count'] = len(members)
    result = pd.concat([base[base.pipeline.ne(pipeline)], pd.DataFrame([row])], ignore_index=True).sort_values('test_RMSE')
    output = benchmark / 'selected_validation_test_comparison_all_variants.csv'
    result.to_csv(output, index=False)
    print('Hidden nodes:', manifest['ardlnn_wrapper_effective_hidden_units'] if args.wrapper else manifest['ardlnn_effective_hidden_units'])
    print('Lag specification:', manifest['ardlnn_wrapper_selected_lag_spec'] if args.wrapper else manifest['ardlnn_lag_spec'])
    print(result[['pipeline','configuration_id','validation_RMSE','test_MSE','test_RMSE','test_RMSE_sd','test_MAE']].to_string(index=False))


if __name__ == '__main__':
    main()
