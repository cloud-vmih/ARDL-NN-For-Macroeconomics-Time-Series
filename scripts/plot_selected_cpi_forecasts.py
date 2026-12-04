"""Plot actual CPI and validation-selected model forecasts for every seed."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    selected = pd.read_csv(args.run_dir / 'selected_configurations.csv')
    forecasts = pd.read_csv(args.run_dir / 'benchmark_forecasts_comparison.csv', parse_dates=['date'])
    data = forecasts.merge(selected[['pipeline', 'configuration_id']], on=['pipeline', 'configuration_id'], validate='many_to_one')
    data = data[data.split.eq('test')]
    seeds = sorted(data.seed.dropna().astype(int).unique())
    models = {'ardl_ffnn_no_vmd': ('ARDL–FFNN', '#0072B2'), 'lstm': ('LSTM', '#009E73'), 'varnn': ('VAR–NN', '#D55E00')}
    fig, axes = plt.subplots(len(seeds), 1, figsize=(14, 3 * len(seeds)), sharex=True, sharey=True, constrained_layout=True)
    naive = data[data.pipeline.eq('naive_last_observation')].sort_values('date')
    for ax, seed in zip(axes, seeds):
        ax.plot(naive.date, naive.actual, color='black', linewidth=1.9, label='Actual CPI inflation', zorder=5)
        ax.plot(naive.date, naive.predicted, color='#888888', linestyle='--', linewidth=.9, alpha=.7, label='Naïve')
        for pipeline, (name, color) in models.items():
            part = data[data.pipeline.eq(pipeline) & data.seed.eq(seed)].sort_values('date')
            if len(part) != len(naive) or not part.date.reset_index(drop=True).equals(naive.date.reset_index(drop=True)):
                raise ValueError(f'Forecast coverage mismatch: {pipeline}, seed={seed}')
            if not (part.actual.to_numpy() == naive.actual.to_numpy()).all():
                raise ValueError('Actual values differ across models')
            config = part.configuration_id.iloc[0]
            width = config.split('_')[0][1:]
            ax.plot(part.date, part.predicted, color=color, linewidth=1.15, label=f'{name} ({width} units)')
        ax.set_title(f'Seed {seed}', loc='left', fontsize=11)
        ax.set_ylabel('Monthly CPI inflation (%)')
        ax.axhline(0, color='#aaaaaa', linewidth=.6)
        ax.grid(alpha=.2)
    axes[0].legend(ncol=5, fontsize=9, loc='upper left')
    axes[-1].set_xlabel('Test forecast month')
    fig.suptitle('CPI test forecasts versus actual values — July 2020 to December 2024\nConfigurations selected by mean validation RMSE; LR = 0.0003', fontsize=14)
    output = args.run_dir / 'figures'
    output.mkdir(exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'selected_test_actual_vs_predicted_by_seed.{extension}', dpi=250, bbox_inches='tight')
    plt.close(fig)
    print(output / 'selected_test_actual_vs_predicted_by_seed.png')


if __name__ == '__main__':
    main()
