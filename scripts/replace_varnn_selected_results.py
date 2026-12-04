"""Replace old VARNN comparison rows with completed select_order runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    root = Path('results/benchmark')
    base_dir = root / 'cpi-benchmark-lr0003-5widths-5seeds-01'
    destination = base_dir / 'selected_validation_test_comparison_all_variants.csv'
    base = pd.read_csv(destination)
    reference = pd.read_csv(base_dir / 'benchmark_forecasts_comparison.csv')
    rows = []
    provenance = []
    for run_id, pipeline in (
        ('cpi-varnn-select-order-grid-01', 'varnn'),
        ('cpi-varnn-select-order-auto-nodes-01', 'varnn_nodes_from_input'),
    ):
        run = root / run_id
        if not (run / 'selected_configurations.csv').exists():
            print(f'Skipping missing run; existing row retained: {run_id}')
            continue
        manifest = json.loads((run / 'manifest.json').read_text())
        if manifest['status'] != 'success' or manifest.get('var_lag_selection_method') != 'statsmodels_VAR_select_order':
            raise ValueError(f'Expected completed select_order run: {run}')
        chosen = pd.read_csv(run / 'selected_configurations.csv')
        config = chosen.loc[chosen.pipeline.eq('varnn')].iloc[0].configuration_id
        metrics = pd.read_csv(run / 'all_config_seed_metrics.csv')
        metrics = metrics[metrics.pipeline.eq('varnn') & metrics.configuration_id.eq(config)]
        forecasts = pd.read_csv(run / 'benchmark_forecasts_comparison.csv')
        row = {'pipeline': pipeline, 'configuration_id': config}
        for split in ('validation', 'test'):
            expected = reference[reference.split.eq(split)].groupby('date').actual.first().sort_index()
            members = metrics[metrics.split.eq(split)]
            expected_seeds = set(reference.seed.dropna())
            if len(members) != len(expected_seeds) or set(members.seed) != expected_seeds:
                raise ValueError('Seed coverage differs')
            for seed in expected_seeds:
                group = forecasts[forecasts.pipeline.eq('varnn') & forecasts.configuration_id.eq(config) & forecasts.split.eq(split) & forecasts.seed.eq(seed)]
                actual = group.set_index('date').actual.sort_index()
                if not actual.index.equals(expected.index) or not np.allclose(actual, expected):
                    raise ValueError(f'Dates/actuals differ: {run_id}/{split}/{seed}')
            for metric in ('MSE','RMSE','MAE','MAPE','R2','Directional_Accuracy'):
                row[f'{split}_{metric}'] = members[metric].mean()
                if split == 'test':
                    row[f'test_{metric}_sd'] = members[metric].std(ddof=1)
            if split == 'test':
                row['test_run_count'] = len(members)
        rows.append(row)
        provenance.append({'pipeline': pipeline, 'source_run': run_id, 'var_order': manifest['var_order'], 'configuration_id': config})
    backup = base_dir / 'selected_validation_test_comparison_before_var_select_order.csv'
    if not backup.exists():
        base.to_csv(backup, index=False)
    updated = pd.concat([base[~base.pipeline.isin([r['pipeline'] for r in rows])], pd.DataFrame(rows)], ignore_index=True).sort_values('test_RMSE')
    updated.to_csv(destination, index=False)
    (base_dir / 'varnn_replacement_sources.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(updated[['pipeline','configuration_id','validation_RMSE','test_MSE','test_RMSE','test_RMSE_sd','test_MAE']].to_string(index=False))


if __name__ == '__main__':
    main()
