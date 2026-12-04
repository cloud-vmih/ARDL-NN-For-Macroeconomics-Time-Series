"""Merge the earlier validation-selected SARIMAX into the selected-model table."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vmd_ardl_ffnn.metrics import evaluate_forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--sarimax', type=Path, required=True)
    args = parser.parse_args()
    base = pd.read_csv(args.benchmark / 'selected_validation_test_comparison_with_rank1.csv')
    forecasts = pd.read_csv(args.sarimax / 'forecasts.csv')
    summary = json.loads((args.sarimax / 'summary.json').read_text())
    reference = pd.read_csv(args.benchmark / 'benchmark_forecasts_comparison.csv')
    row = {
        'pipeline': 'sarimax',
        'configuration_id': f"SARIMAX{tuple(summary['order'])}x{tuple(summary['seasonal_order'])}",
        'test_run_count': 1,
    }
    for split in ('validation', 'test'):
        part = forecasts[forecasts.split.eq(split)].sort_values('date')
        actual = part.set_index('date').actual
        expected = reference[reference.split.eq(split)].groupby('date').actual.first().sort_index()
        if not actual.index.equals(expected.index) or not np.allclose(actual, expected):
            raise ValueError(f'SARIMAX {split} dates/actuals differ from benchmark')
        scores = evaluate_forecast(part.actual, part.predicted)
        for metric, value in scores.items():
            row[f'{split}_{metric}'] = value
            if split == 'test':
                row[f'test_{metric}_sd'] = np.nan
    combined = pd.concat([base[base.pipeline.ne('sarimax')], pd.DataFrame([row])], ignore_index=True)
    combined = combined.sort_values('test_RMSE').reset_index(drop=True)
    output = args.benchmark / 'selected_validation_test_comparison_with_rank1_sarimax.csv'
    combined.to_csv(output, index=False)
    print(combined[['pipeline','configuration_id','validation_RMSE','test_MSE','test_RMSE','test_RMSE_sd','test_MAE']].to_string(index=False))
    print(output)


if __name__ == '__main__':
    main()
