"""Add the earlier validation-selected grid-width wrapper to the latest run."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def main():
    root = Path('results/benchmark')
    old = root / 'cpi-benchmark-lr0003-5widths-5seeds-01'
    new = root / 'cpi-benchmark-7models-01'
    source = pd.read_csv(old / 'selected_validation_test_comparison.csv')
    row = source[source.pipeline.eq('ardl_ffnn_no_vmd')].copy()
    assert len(row) == 1
    config = row.configuration_id.iloc[0]
    previous = pd.read_csv(old / 'benchmark_forecasts_comparison.csv')
    current = pd.read_csv(new / 'benchmark_forecasts_comparison.csv')
    for split in ('validation', 'test'):
        expected = current[current.split.eq(split)].groupby('date').actual.first().sort_index()
        chosen = previous[previous.pipeline.eq('ardl_ffnn_no_vmd') & previous.configuration_id.eq(config) & previous.split.eq(split)]
        assert set(chosen.seed.dropna()) == set(current.seed.dropna())
        for _, group in chosen.groupby('seed'):
            actual = group.set_index('date').actual.sort_index()
            assert actual.index.equals(expected.index) and np.allclose(actual, expected)
    base = pd.read_csv(new / 'selected_validation_test_comparison.csv')
    result = pd.concat([base[base.pipeline.ne('ardl_ffnn_no_vmd')], row], ignore_index=True).sort_values('test_RMSE')
    result.to_csv(new / 'selected_validation_test_comparison_with_previous_wrapper.csv', index=False)
    (new / 'previous_wrapper_source.json').write_text(json.dumps({'source_run': str(old), 'pipeline': 'ardl_ffnn_no_vmd', 'configuration_id': config}, indent=2))
    print(result[['pipeline','validation_RMSE','test_MSE','test_RMSE','test_RMSE_sd','test_MAE']].to_string(index=False))


if __name__ == '__main__':
    main()
