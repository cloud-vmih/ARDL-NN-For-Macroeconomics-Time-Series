"""Export fixed-window housing growth and stock return panels from FRED-MD."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    source = Path('data/2026-10-MD.csv')
    raw = pd.read_csv(source, skiprows=[1])
    raw.index = pd.to_datetime(raw.pop('sasdate'))
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError('Expected unique chronological source dates')
    definitions = {
        'HOUST_growth_4_exogs_FRED_MD_2026_10_1995_2024': [
            ('HOUST_growth_mom_pct','HOUST','logdiff'),
            ('PERMIT_growth_mom_pct','PERMIT','logdiff'),
            ('GS10','GS10','level'), ('RPI_growth_mom_pct','RPI','logdiff'),
            ('UNRATE','UNRATE','level')],
        'SP500_return_4_exogs_FRED_MD_2026_10_1995_2024': [
            ('SP500_return_mom_pct','S&P 500','logdiff'),
            ('T10YFFM','T10YFFM','level'), ('BAAFFM','BAAFFM','level'),
            ('INDPRO_growth_mom_pct','INDPRO','logdiff'),
            ('CPIAUCSL_growth_mom_pct','CPIAUCSL','logdiff')],
    }
    for name, columns in definitions.items():
        panel = pd.DataFrame(index=raw.index)
        transforms = {}
        for output, column, transform in columns:
            if transform == 'logdiff':
                if (raw[column].dropna() <= 0).any():
                    raise ValueError(f'Nonpositive log input: {column}')
                panel[output] = 100 * np.log(raw[column]).diff()
                transforms[output] = f'100 * diff(log({column}))'
            else:
                panel[output] = raw[column]
                transforms[output] = 'level'
        panel = panel.loc['1995-01-01':'2024-12-01']
        if not panel.index.equals(pd.date_range('1995-01-01','2024-12-01',freq='MS')) or not np.isfinite(panel.to_numpy()).all():
            raise ValueError(f'Incomplete fixed-window panel: {name}')
        panel.index.name = 'date'
        output = Path('data') / f'{name}.csv'
        panel.to_csv(output,float_format='%.12g')
        metadata = dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            output=str(output), output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            target=columns[0][0],features=[c[0] for c in columns[1:]],transformations=transforms,
            source_columns={c[0]:c[1] for c in columns},already_transformed=True,
            preprocessing_note='Preserve supplied transformations; no additional differencing.',
            rows=360,start='1995-01-01',end='2024-12-01',source_release_timing_verified=False)
        output.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        print(output, panel.shape)


if __name__ == '__main__': main()
