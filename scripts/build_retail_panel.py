"""Build the requested monthly retail-consumption panel from local FRED-MD."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    source = Path('data/2026-10-MD.csv')
    output = Path('data/RETAILx_growth_4_exogs_FRED_MD_2026_10_1995_2024.csv')
    data = pd.read_csv(source, skiprows=[1])
    data['sasdate'] = pd.to_datetime(data['sasdate'])
    data = data.set_index('sasdate').sort_index()
    if data.index.has_duplicates:
        raise ValueError('Duplicate dates in FRED-MD input')
    panel = pd.DataFrame(index=data.index)
    transforms = {}
    for name in ('RETAILx', 'RPI', 'PAYEMS', 'CPIAUCSL'):
        if (data[name].dropna() <= 0).any():
            raise ValueError(f'{name} contains nonpositive values; log is undefined')
        col = f'{name}_growth_mom_pct'
        panel[col] = np.log(data[name]).diff() * 100
        transforms[col] = f'100 * (log({name}[t]) - log({name}[t-1]))'
    panel['UMCSENTx_diff1'] = data['UMCSENTx'].diff()
    transforms['UMCSENTx_diff1'] = 'UMCSENTx[t] - UMCSENTx[t-1]'
    panel = panel[['RETAILx_growth_mom_pct', 'RPI_growth_mom_pct', 'PAYEMS_growth_mom_pct', 'UMCSENTx_diff1', 'CPIAUCSL_growth_mom_pct']]
    panel = panel.loc['1995-01-01':'2024-12-01']
    valid = np.isfinite(panel.to_numpy()).all(axis=1)
    complete = panel.loc[valid].copy()
    if complete.empty:
        raise ValueError('No complete observations')
    gaps = pd.date_range(complete.index.min(), complete.index.max(), freq='MS').difference(complete.index)
    if len(complete) != 360 or len(gaps):
        raise ValueError('Expected complete 360-month retail comparison panel')
    complete.index.name = 'date'
    complete.to_csv(output, float_format='%.12g')
    metadata = dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        output=str(output), output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        target='RETAILx_growth_mom_pct', features=list(complete.columns[1:]),
        transformations=transforms, already_transformed=True,
        preprocessing_note='All columns already transformed; do not difference or log again.',
        start=str(complete.index.min().date()), end=str(complete.index.max().date()),
        rows=len(complete), dropped_rows=int((~valid).sum()),
        internal_missing_months=[str(date.date()) for date in gaps],
        source_release_timing_verified=False)
    output.with_suffix('.metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    if len(gaps):
        contiguous = complete.loc[complete.index < gaps[0]]
        contiguous_output = output.with_name(output.stem.replace('complete_cases', 'contiguous') + '.csv')
        contiguous.to_csv(contiguous_output, float_format='%.12g')
        contiguous_metadata = dict(metadata, output=str(contiguous_output),
            output_sha256=hashlib.sha256(contiguous_output.read_bytes()).hexdigest(),
            end=str(contiguous.index.max().date()), rows=len(contiguous), internal_missing_months=[],
            selection_note='Continuous history before the first internal missing month; no imputation.')
        contiguous_output.with_suffix('.metadata.json').write_text(json.dumps(contiguous_metadata, indent=2), encoding='utf-8')
        print('Contiguous panel:', contiguous_output, len(contiguous), 'rows')
    print(json.dumps(metadata, indent=2))
    print(complete.head().to_string())


if __name__ == '__main__':
    main()
