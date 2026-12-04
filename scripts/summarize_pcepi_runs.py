"""Combine completed PCEPI configurations from the interrupted and continuation runs."""
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    root = Path('results/benchmark')
    sources = [root / 'pcepi-inflation-benchmark-8models-01', root / 'pcepi-inflation-remaining-models-01']
    metrics = pd.concat([pd.read_csv(r / 'all_config_seed_metrics.csv').assign(source_run=r.name) for r in sources], ignore_index=True)
    if metrics.duplicated(['pipeline','configuration_id','seed','split']).any():
        raise ValueError('Duplicate model/configuration/seed results across runs')
    references = {}
    for r in sources:
        f = pd.read_csv(r / 'benchmark_forecasts_comparison.csv')
        for split, g in f.groupby('split'):
            actual = g.groupby('date').actual.first().sort_index()
            if split in references:
                assert actual.index.equals(references[split].index) and np.allclose(actual, references[split])
            references[split] = actual
    names = ['MSE','RMSE','MAE','MAPE','R2','Directional_Accuracy']
    configs = metrics.groupby(['pipeline','configuration_id','split'],as_index=False)[names].mean()
    selected = configs[configs.split.eq('validation')].sort_values('RMSE').groupby('pipeline').head(1)
    members = metrics.merge(selected[['pipeline','configuration_id']],on=['pipeline','configuration_id'],validate='many_to_one')
    rows = []
    for (pipeline, config), g in members.groupby(['pipeline','configuration_id']):
        row = dict(pipeline=pipeline,configuration_id=config,source_run=g.source_run.iloc[0])
        for split in ('validation','test'):
            part = g[g.split.eq(split)]
            assert len(part) == (1 if pipeline in {'sarimax','naive_last_observation'} else 5)
            for name in names:
                row[f'{split}_{name}'] = part[name].mean()
                if split == 'test': row[f'test_{name}_sd'] = part[name].std()
        rows.append(row)
    output = root / 'pcepi-inflation-combined-summary'
    output.mkdir(exist_ok=True)
    table = pd.DataFrame(rows).sort_values('test_RMSE')
    table.to_csv(output / 'selected_validation_test_comparison.csv',index=False)
    metrics.to_csv(output / 'all_config_seed_metrics.csv',index=False)
    print(table[['pipeline','configuration_id','validation_RMSE','test_MSE','test_RMSE','test_RMSE_sd','test_MAE']].to_string(index=False))
    print(output)


if __name__ == '__main__': main()
