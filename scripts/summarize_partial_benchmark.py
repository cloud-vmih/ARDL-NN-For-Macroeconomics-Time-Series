"""Summarize completed configurations without marking an unfinished run complete."""
import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    metrics = pd.read_csv(args.run_dir / 'all_config_seed_metrics.csv')
    cols = ['MSE','RMSE','MAE','R2','Directional_Accuracy']
    summary = metrics.groupby(['pipeline','configuration_id','split'])[cols].mean()
    summary['RMSE_sd'] = metrics.groupby(['pipeline','configuration_id','split']).RMSE.std()
    summary['run_count'] = metrics.groupby(['pipeline','configuration_id','split']).size()
    summary.to_csv(args.run_dir / 'partial_configuration_summary.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
