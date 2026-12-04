"""Export a four-exogenous-variable PCE inflation panel from local FRED-MD."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    source = Path('data/2026-10-MD.csv')
    output = Path('data/PCEPI_inflation_4_exogs_FRED_MD_2026_10_1995_2024.csv')
    names = ['OILPRICEx', 'FEDFUNDS', 'INDPRO', 'TWEXAFEGSMTHx']
    raw = pd.read_csv(source, skiprows=[1])
    codes = pd.read_csv(source, nrows=1)
    raw['sasdate'] = pd.to_datetime(raw['sasdate'])
    raw = raw.set_index('sasdate').sort_index()
    if raw.index.has_duplicates:
        raise ValueError('Duplicate monthly dates')
    target = 100 * (raw['PCEPI'] / raw['PCEPI'].shift(1) - 1)
    panel = raw[names].copy()
    panel.insert(0, 'PCEPI_inflation_mom_pct', target)
    panel = panel.loc['1995-01-01':'2024-12-01']
    if not panel.index.equals(pd.date_range('1995-01-01', '2024-12-01', freq='MS')):
        raise ValueError('Incomplete monthly coverage')
    if not np.isfinite(panel.to_numpy(float)).all():
        raise ValueError('Missing or nonfinite panel values')
    panel.index.name = 'date'
    panel.to_csv(output, float_format='%.10g')
    metadata = {
        'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'output': str(output), 'output_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'target': 'PCEPI_inflation_mom_pct', 'target_formula': '100 * (PCEPI[t] / PCEPI[t-1] - 1)',
        'features': names, 'exog_transform_applied': 'none; raw FRED-MD values',
        'fred_md_transform_codes': {name: int(codes[name].iloc[0]) for name in ['PCEPI', *names]},
        'rows': len(panel), 'start': '1995-01-01', 'end': '2024-12-01',
        'source_release_timing_verified': False,
    }
    output.with_suffix('.metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(output)
    print(panel.head().to_string())
    print('Shape:', panel.shape)


if __name__ == '__main__':
    main()
