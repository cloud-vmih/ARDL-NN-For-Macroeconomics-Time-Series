"""Append the input-sized VARNN variant to the selected benchmark comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--variant', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.variant / 'manifest.json').read_text())
    if manifest['status'] != 'success' or not manifest.get('varnn_nodes_from_input'):
        raise ValueError('Expected completed input-sized VARNN run')
    base = pd.read_csv(args.benchmark / 'selected_validation_test_comparison_with_rank1_sarimax.csv')
    selected = pd.read_csv(args.variant / 'selected_configurations.csv')
    winner = selected.loc[selected.pipeline.eq('varnn')].iloc[0].configuration_id
    metrics = pd.read_csv(args.variant / 'all_config_seed_metrics.csv')
    metrics = metrics[metrics.pipeline.eq('varnn') & metrics.configuration_id.eq(winner)]
    forecasts = pd.read_csv(args.variant / 'benchmark_forecasts_comparison.csv')
    reference = pd.read_csv(args.benchmark / 'benchmark_forecasts_comparison.csv')
    for split in ('validation', 'test'):
        expected = reference[reference.split.eq(split)].groupby('date').actual.first().sort_index()
        members = forecasts[forecasts.split.eq(split) & forecasts.pipeline.eq('varnn')]
        for seed, group in members.groupby('seed'):
            actual = group.set_index('date').actual.sort_index()
            if not actual.index.equals(expected.index) or not np.allclose(actual, expected):
                raise ValueError(f'Dates/actual values differ: {split}, seed {seed}')
    val = metrics[metrics.split.eq('validation')]
    test = metrics[metrics.split.eq('test')]
    expected_seeds = set(reference.seed.dropna())
    if set(test.seed) != expected_seeds or set(val.seed) != expected_seeds:
        raise ValueError('Seed sets differ')
    row = dict(pipeline='varnn_nodes_from_input', configuration_id=winner, test_run_count=len(test))
    for metric in ('MSE','RMSE','MAE','MAPE','R2','Directional_Accuracy'):
        row[f'validation_{metric}'] = val[metric].mean()
        row[f'test_{metric}'] = test[metric].mean()
        row[f'test_{metric}_sd'] = test[metric].std(ddof=1)
    result = pd.concat([base[base.pipeline.ne('varnn_nodes_from_input')], pd.DataFrame([row])], ignore_index=True).sort_values('test_RMSE')
    output = args.benchmark / 'selected_validation_test_comparison_all_variants.csv'
    result.to_csv(output, index=False)
    print('VAR lag:', manifest['var_order'], 'Hidden nodes:', manifest['varnn_effective_hidden_units'])
    print(result[['pipeline','configuration_id','validation_RMSE','test_MSE','test_RMSE','test_RMSE_sd','test_MAE']].to_string(index=False))
    print(output)


if __name__ == '__main__':
    main()
