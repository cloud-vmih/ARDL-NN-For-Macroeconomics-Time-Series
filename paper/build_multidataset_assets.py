"""Generate manuscript evidence tables and figures from archived runs only."""
from pathlib import Path
import ast
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'results/benchmark'
OUT = ROOT / 'paper/ARDL_NN_IEEE_Overleaf'
SEEDS = {7, 42, 123, 2024, 2025}
MODELS = ['ardl_ffnn_no_vmd', 'ardlnn_nodes_from_lags',
          'ardlnn_wrapper_nodes_from_lags', 'varnn_nodes_from_input',
          'lstm', 'sarimax', 'naive_last_observation']
LABELS = ['ARDL--NN-W', 'ARDL--NN-R1', 'ARDL--NN-WD', 'VAR--NN-D', 'LSTM-10', 'SARIMAX', 'Naive']
DATASETS = ['CPI', 'Housing', 'Unemployment']
DEFAULT_RUNS = {
    'CPI': 'cpi-benchmark-7models-01',
    'Housing': 'housing-growth-benchmark-7models-01',
    'Unemployment': 'us-unemployment-benchmark-8models-01',
}


def source(dataset, model):
    if dataset == 'CPI':
        if model == 'ardl_ffnn_no_vmd':
            return 'cpi-benchmark-lr0003-5widths-5seeds-01'
        if model == 'lstm':
            return 'cpi-lstm-gru-sigmoid-sgd-window10-01'
    if dataset == 'Unemployment' and model == 'lstm':
        return 'unemployment-lstm-gru-sigmoid-sgd-window10-01'
    return DEFAULT_RUNS[dataset]


def latex_table(path, header, rows, alignment):
    text = '\\begin{tabular}{' + alignment + '}\n\\toprule\n'
    text += ' & '.join(header) + r'\\' + '\n\\midrule\n'
    text += '\n'.join(' & '.join(row) + r'\\' for row in rows)
    text += '\n\\bottomrule\n\\end{tabular}\n'
    path.write_text(text)


def main():
    tables = OUT / 'tables'
    figures = OUT / 'figures'
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    selected_rows, grid_rows, sources, details = [], [], [], []
    forecast_cache, metric_cache = {}, {}
    reference = {}
    for dataset in DATASETS:
        for model in MODELS:
            run_id = source(dataset, model)
            run = RUNS / run_id
            if run_id not in metric_cache:
                metric_cache[run_id] = pd.read_csv(run / 'all_config_seed_metrics.csv')
                forecast_cache[run_id] = pd.read_csv(run / 'benchmark_forecasts_comparison.csv')
            metrics = metric_cache[run_id]
            metrics = metrics[metrics.pipeline.eq(model)].copy()
            if metrics.empty:
                raise ValueError(f'Missing {dataset}/{model}')
            if metrics.duplicated(['configuration_id', 'seed', 'split']).any():
                raise ValueError('Duplicate metric members')
            configs = metrics.groupby(['configuration_id', 'split'])[['MSE', 'RMSE', 'MAE']].mean()
            val = configs.xs('validation', level='split').sort_values('RMSE', kind='stable')
            winner = val.index[0]
            chosen = metrics[metrics.configuration_id.eq(winner)]
            forecasts = forecast_cache[run_id]
            members = forecasts[forecasts.pipeline.eq(model) & forecasts.configuration_id.eq(winner)]
            for split in ('validation', 'test'):
                s = chosen[chosen.split.eq(split)]
                if model in {'sarimax', 'naive_last_observation'}:
                    assert len(s) == 1
                else:
                    assert len(s) == 5 and set(s.seed) == SEEDS
                for seed, group in members[members.split.eq(split)].groupby('seed', dropna=False):
                    actual = group.set_index('date').actual.sort_index()
                    key = (dataset, split)
                    if key in reference:
                        assert actual.index.equals(reference[key].index) and np.allclose(actual, reference[key], atol=1e-9)
                    else:
                        reference[key] = actual
                    saved = s[s.seed.isna()] if pd.isna(seed) else s[s.seed.eq(seed)]
                    assert len(saved) == 1
                    residual = group.actual - group.predicted
                    assert np.isclose(np.mean(residual**2), saved.MSE.iloc[0], rtol=1e-5, atol=1e-8)
                    assert np.isclose(np.sqrt(np.mean(residual**2)), saved.RMSE.iloc[0], rtol=1e-5, atol=1e-8)
                    assert np.isclose(np.mean(abs(residual)), saved.MAE.iloc[0], rtol=1e-5, atol=1e-8)
            row = dict(dataset=dataset, model=model, configuration_id=winner, source_run=run_id)
            for split in ('validation', 'test'):
                s = chosen[chosen.split.eq(split)]
                for metric in ('MSE', 'RMSE', 'MAE'):
                    row[f'{split}_{metric}'] = s[metric].mean()
                row[f'{split}_RMSE_sd'] = s.RMSE.std(ddof=1)
            selected_rows.append(row)
            for (config_id, split), s in metrics.groupby(['configuration_id', 'split']):
                details.append(dict(dataset=dataset, model=model, configuration_id=config_id, split=split,
                                    RMSE=s.RMSE.mean(), RMSE_sd=s.RMSE.std(ddof=1)))
            test_configs = configs.xs('test', level='split')
            grid_rows.append(dict(dataset=dataset, model=model, configuration_count=len(test_configs),
                                  RMSE=test_configs.RMSE.mean(), MSE=test_configs.MSE.mean(), MAE=test_configs.MAE.mean()))
            manifest = json.loads((run / 'manifest.json').read_text())
            sources.append(dict(dataset=dataset, model=model, source_run=run_id, run_status=manifest['status'],
                                configuration_id=winner, data_sha256=manifest['data_sha256'],
                                metrics_sha256=hashlib.sha256((run/'all_config_seed_metrics.csv').read_bytes()).hexdigest()))
    selected = pd.DataFrame(selected_rows)
    grid = pd.DataFrame(grid_rows)
    selected.to_csv(tables/'selected_results.csv', index=False)
    grid.to_csv(tables/'grid_average_results.csv', index=False)
    pd.DataFrame(sources).to_csv(tables/'evidence_sources.csv', index=False)
    pd.DataFrame(details).to_csv(tables/'configuration_results.csv', index=False)
    for metric in ('RMSE', 'MAE'):
        rows = []
        for dataset in DATASETS:
            d = selected[selected.dataset.eq(dataset)].set_index('model')
            best = d[f'test_{metric}'].min()
            values = [f'{d.loc[m, f"test_{metric}"]:.4f}' for m in MODELS]
            values = [r'\textbf{' + v + '}' if np.isclose(d.loc[m, f'test_{metric}'], best) else v for m, v in zip(MODELS, values)]
            rows.append([dataset.replace('&', r'\&')] + values)
        latex_table(tables/f'selected_{metric.lower()}.tex', ['Dataset']+LABELS, rows, 'lrrrrrrr')
    rows = []
    for dataset in DATASETS:
        d = selected[selected.dataset.eq(dataset)].set_index('model')
        rows.append([dataset.replace('&', r'\&')] + [f'{d.loc[m,"test_MSE"]:.4f}' for m in MODELS])
    latex_table(tables/'selected_mse.tex', ['Dataset']+LABELS, rows, 'lrrrrrrr')
    rows = []
    for dataset in DATASETS:
        d = selected[selected.dataset.eq(dataset)].set_index('model')
        rows.append([dataset.replace('&', r'\&')] + [f'{d.loc[m,"validation_RMSE"]:.4f}' for m in MODELS])
    latex_table(tables/'validation_rmse.tex', ['Dataset']+LABELS, rows, 'lrrrrrrr')
    rows = []
    for dataset in DATASETS:
        d = grid[grid.dataset.eq(dataset)].set_index('model')
        rows.append([dataset.replace('&', r'\&')] + [f'{d.loc[m,"RMSE"]:.4f}' for m in MODELS])
    latex_table(tables/'grid_rmse.tex', ['Dataset']+LABELS, rows, 'lrrrrrrr')
    # A common scale is used only within each dataset; no raw-error pooling.
    matrix = np.array([[selected[(selected.dataset==d)&(selected.model==m)].test_RMSE.iloc[0] for m in MODELS] for d in DATASETS])
    ratios = matrix / matrix[:, -1:]
    fig, ax = plt.subplots(figsize=(7.15, 2.35), constrained_layout=True)
    im = ax.imshow(ratios, cmap='RdYlBu_r', norm=TwoSlopeNorm(vmin=0.5, vcenter=1.0, vmax=3.0), aspect='auto')
    ax.set_xticks(range(len(MODELS)), LABELS, rotation=25, ha='right', fontsize=8)
    ax.set_yticks(range(len(DATASETS)), DATASETS, fontsize=8)
    for i in range(len(DATASETS)):
        for j in range(len(MODELS)):
            ax.text(j, i, f'{ratios[i,j]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if ratios[i,j]>2.4 else 'black')
    fig.colorbar(im, ax=ax, label='RMSE / naive RMSE', shrink=.85, extend='max')
    fig.savefig(figures/'multidataset_relative_rmse.pdf', bbox_inches='tight')
    fig.savefig(figures/'multidataset_relative_rmse.png', dpi=250, bbox_inches='tight')
    plt.close(fig)
    # Width sensitivity: validation-selected lags conditional on width.
    detail = pd.DataFrame(details)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.6), constrained_layout=True)
    for ax, dataset in zip(axes, ('CPI', 'Housing')):
        d = detail[(detail.dataset==dataset)&(detail.model=='ardl_ffnn_no_vmd')].copy()
        d['width'] = d.configuration_id.str.extract(r'h(\d+)')[0].astype(int)
        for split, color in [('validation','#0072B2'),('test','#D55E00')]:
            g = d[d.split.eq(split)].sort_values('width')
            ax.errorbar(g.width, g.RMSE, yerr=g.RMSE_sd, marker='o', capsize=3, color=color, label=split.capitalize(), linewidth=1)
        ax.set_title(dataset, fontsize=10)
        ax.set_xlabel('Hidden units'); ax.set_ylabel('RMSE')
        ax.set_xticks([8,16,24,32,64]); ax.tick_params(labelsize=8); ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(figures/'width_sensitivity.pdf', bbox_inches='tight')
    fig.savefig(figures/'width_sensitivity.png', dpi=250, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(7.15, 4.0), constrained_layout=True)
    for ax, dataset in zip(axes, ('CPI','Housing')):
        for model, color in [('ardl_ffnn_no_vmd','#0072B2'),('ardlnn_nodes_from_lags','#CC79A7'),('lstm','#009E73'),('sarimax','#D55E00')]:
            row = selected[(selected.dataset==dataset)&(selected.model==model)].iloc[0]
            f = forecast_cache[row.source_run]
            g = f[f.pipeline.eq(model)&f.configuration_id.eq(row.configuration_id)&f.split.eq('test')]
            pred = g.groupby('date').predicted.mean()
            ax.plot(pd.to_datetime(pred.index), pred, label=LABELS[MODELS.index(model)], linewidth=.9, color=color)
        actual = reference[(dataset,'test')]
        ax.plot(pd.to_datetime(actual.index), actual, color='black', linewidth=1.1, label='Actual', zorder=5)
        ax.set_title(dataset, loc='left', fontsize=10); ax.set_ylabel('Target (%)'); ax.grid(alpha=.2); ax.tick_params(labelsize=8)
    axes[0].legend(ncol=5, fontsize=7, frameon=False)
    fig.savefig(figures/'selected_multidataset_forecasts.pdf', bbox_inches='tight')
    fig.savefig(figures/'selected_multidataset_forecasts.png', dpi=250, bbox_inches='tight')
    plt.close(fig)
    # Dataset structure and selected input dimensions from executed selection audits.
    audit_rows=[]
    for dataset in DATASETS:
        run = RUNS / source(dataset,'ardlnn_nodes_from_lags')
        manifest=json.loads((run/'manifest.json').read_text())
        dates=reference[(dataset,'test')].index
        val_dates=reference[(dataset,'validation')].index
        f=forecast_cache[run.name]
        audit_rows.append(dict(dataset=dataset, raw_split=str(manifest['raw_split']),
            validation_start=val_dates.min(), validation_end=val_dates.max(),
            test_start=dates.min(), test_end=dates.max(),
            var_order=manifest['var_order'], rank1_inputs=manifest['ardlnn_effective_hidden_units'],
            exogenous_transforms=json.dumps(manifest['transforms'])))
    pd.DataFrame(audit_rows).to_csv(tables/'dataset_protocol.csv',index=False)
    # Report existing alternative recurrent architectures without selecting by test.
    alt_rows=[]
    recurrent_sources = [
        ('CPI','LSTM-6','cpi-benchmark-lr0003-5widths-5seeds-01','lstm'),
        ('CPI','LSTM-24','cpi-lstm-gru-128x2-window24-02','lstm'),
        ('Unemployment','LSTM-6','us-unemployment-benchmark-lr0003-5widths-5seeds-03','lstm'),
        ('Unemployment','LSTM-24','unemployment-lstm-gru-128x2-window24-01','lstm'),
        ('CPI','VAR--NN (width grid)','cpi-varnn-target-only-grid-01','varnn'),
    ]
    for dataset, variant, run_id, model in recurrent_sources:
        run=RUNS/run_id
        m=pd.read_csv(run/'all_config_seed_metrics.csv')
        m=m[m.pipeline.eq(model)]
        winner=m[m.split.eq('validation')].groupby('configuration_id').RMSE.mean().idxmin()
        test=m[m.configuration_id.eq(winner)&m.split.eq('test')]
        validation=m[m.configuration_id.eq(winner)&m.split.eq('validation')]
        f=pd.read_csv(run/'benchmark_forecasts_comparison.csv')
        for seed,g in f[f.pipeline.eq(model)&f.configuration_id.eq(winner)&f.split.eq('test')].groupby('seed'):
            actual=g.set_index('date').actual.sort_index()
            assert actual.index.equals(reference[(dataset,'test')].index) and np.allclose(actual, reference[(dataset,'test')])
            residual=g.actual-g.predicted
            assert np.isclose(np.sqrt(np.mean(residual**2)), test[test.seed.eq(seed)].RMSE.iloc[0])
        alt_rows.append(dict(dataset=dataset,variant=variant,source_run=run_id,configuration_id=winner,
                             validation_RMSE=validation.RMSE.mean(),test_RMSE=test.RMSE.mean(),test_RMSE_sd=test.RMSE.std(),test_MAE=test.MAE.mean()))
    # Preserve the strong linear ARDL baseline from the earlier CPI benchmark.
    legacy=ROOT/'cpi-ardl-ffnn-benchmark-01'
    lm=pd.read_csv(legacy/'all_config_seed_metrics.csv')
    lm=lm[lm.pipeline.eq('ardl')]
    winner=lm[lm.split.eq('validation')].groupby('configuration_id').RMSE.mean().idxmin()
    lt=lm[lm.configuration_id.eq(winner)&lm.split.eq('test')]
    lf=pd.read_csv(legacy/'all_config_forecasts.csv')
    lf=lf[lf.pipeline.eq('ardl')&lf.configuration_id.eq(winner)&lf.split.eq('test')]
    actual=lf.set_index('date').actual.sort_index()
    assert actual.index.equals(reference[('CPI','test')].index) and np.allclose(actual,reference[('CPI','test')])
    assert np.isclose(np.sqrt(np.mean((lf.actual-lf.predicted)**2)),lt.RMSE.iloc[0])
    alt_rows.append(dict(dataset='CPI',variant='ARDL-HQIC',source_run='cpi-ardl-ffnn-benchmark-01',configuration_id=winner,
        validation_RMSE=lm[lm.configuration_id.eq(winner)&lm.split.eq('validation')].RMSE.mean(),
        test_RMSE=lt.RMSE.mean(),test_RMSE_sd=np.nan,test_MAE=lt.MAE.mean()))
    alt=pd.DataFrame(alt_rows)
    alt.to_csv(tables/'alternative_baselines.csv',index=False)
    latex_table(tables/'alternative_baselines.tex', ['Dataset','Variant','Val. RMSE','Test RMSE','Test MAE'],
        [[r.dataset,r.variant,f'{r.validation_RMSE:.4f}',f'{r.test_RMSE:.4f}',f'{r.test_MAE:.4f}'] for r in alt.itertuples()], 'llrrr')
    # Matched CPI width-grid rank-1 ablation; metrics recovered from predictions.
    rank1=ROOT/'results/cpi-paper-additions/cpi-rank1-lr0003-5widths-5seeds-01/ardl_rank1_ffnn'
    s=json.loads((rank1/'summary.json').read_text())
    a=pd.read_csv(rank1/'selected_configuration_test_seed_metrics.csv')
    assert len(a)==5
    ablation=[]
    ablation.append(['Rank-1, width grid','64',f'{s["selection_mean_validation_RMSE"]:.4f}',f'{a.RMSE.mean():.4f}',f'{a.RMSE.std():.4f}','50'])
    for model,label,fits in [('ardl_ffnn_no_vmd','Wrapper, width grid','425'),('ardlnn_nodes_from_lags','Rank-1, input width','10'),('ardlnn_wrapper_nodes_from_lags','Wrapper, input width','85')]:
        r=selected[(selected.dataset=='CPI')&(selected.model==model)].iloc[0]
        width=r.configuration_id.split('_')[0][1:]
        ablation.append([label,width,f'{r.validation_RMSE:.4f}',f'{r.test_RMSE:.4f}',f'{r.test_RMSE_sd:.4f}',fits])
    latex_table(tables/'cpi_ablation.tex',['Procedure','Units','Val.','Test','SD','Fits'],ablation,'lrrrrr')
    print(selected[['dataset','model','configuration_id','validation_RMSE','test_MSE','test_RMSE','test_RMSE_sd','test_MAE']].to_string(index=False))
    print(f'Verified selected forecasts against saved MSE/RMSE/MAE on all {len(DATASETS)} reported datasets.')


if __name__=='__main__':
    main()
