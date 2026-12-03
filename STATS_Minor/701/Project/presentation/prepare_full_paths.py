import base64
import csv
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / 'data'
FIGURES = ROOT / 'figures'
COLORS = ['#222222', '#0072B2', '#B21C3F', '#008B8B', '#D55E00']
LABELS = ['Observed', 'Affine', 'Resampling', 'Kernel', 'AR(1)']


def main():
    FIGURES.mkdir(exist_ok=True)
    metadata = json.loads((DATA / 'metadata.json').read_text())
    with (PROJECT / 'data/DEXUSUK.csv').open(newline='') as stream:
        prices = [row for row in csv.DictReader(stream) if row['DEXUSUK'] not in {'', '.', 'NA'}]
    return_dates = np.array([row['observation_date'] for row in prices[1:]], dtype='datetime64[D]')
    manifest = {'forecast_seed': 701, 'ensemble_size': 512, 'lead': 1, 'series': {}}
    for dataset, prefix in [('real', ''), ('simulation', 'simulated_sv_')]:
        source = PROJECT / 'results' / f'{prefix}enkf_ar1_prediction_viewer.html'
        payload = json.loads(re.search(r'<script type="application/json" id="forecast-data">(.*?)</script>', source.read_text(), re.S)[1])
        targets = np.array(payload['origins']) + 1
        valid = targets < len(payload['observed'])
        targets = targets[valid]
        path = metadata['datasets'][dataset]['path_one_based'] - 1
        series = [np.array(payload['observed'])[targets]]
        for key in ['enkf', 'resampling', 'kernel', 'ar1']:
            encoded = payload[key] if key == 'ar1' else payload[key]['512']
            values = np.frombuffer(base64.b64decode(encoded), dtype='<f4').reshape(payload['display_count'], payload['horizon_count'], payload['length'])
            series.append(values[path, 0, valid])
        series = np.array(series)
        assert np.isfinite(series).all() and series.shape == (5, 2803)
        x = return_dates[targets] if dataset == 'real' else targets + 1
        with (DATA / f'full_paths_{dataset}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['target_index', 'date' if dataset == 'real' else 'time', 'observed', 'affine', 'resampling', 'kernel', 'ar1'])
            writer.writerows([int(t + 1), str(date), *[float(v) for v in values]] for t, date, values in zip(targets, x, series.T))
        with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False}):
            fig, axes = plt.subplots(5, 1, figsize=(9.2, 4.65), sharex=True, sharey=True)
            bound = np.max(np.abs(series)) * 1.05
            for ax, values, color, label in zip(axes, series, COLORS, LABELS):
                ax.plot(x, values, color=color, linewidth=.44, rasterized=False)
                ax.set_ylim(-bound, bound)
                ax.axhline(0, color='#555555', linewidth=.35, alpha=.5)
                ax.grid(axis='x', color='#dddddd', linewidth=.4)
                ax.tick_params(labelsize=7, length=2, pad=2)
                ax.set_ylabel(label, color=color, fontsize=8, rotation=0, ha='right', va='center', labelpad=16)
                ax.yaxis.set_major_locator(plt.MaxNLocator(3))
                ax.spines['left'].set_color('#999999')
                ax.spines['bottom'].set_color('#aaaaaa')
                ax.margins(x=0)
            if dataset == 'real':
                axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
                axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
                axes[-1].set_xlabel('Forecast target date', fontsize=8)
            else:
                axes[-1].set_xlabel('Forecast target time', fontsize=8)
            fig.text(.015, .54, 'Log return', rotation=90, fontsize=9, va='center')
            fig.subplots_adjust(left=.20, right=.992, top=.99, bottom=.085, hspace=.14)
            fig.savefig(FIGURES / f'full_paths_{dataset}.pdf')
            fig.savefig(FIGURES / f'full_paths_{dataset}.png', dpi=190)
            plt.close(fig)
        manifest['series'][dataset] = {'source': str(source.relative_to(PROJECT)), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'path_one_based': int(path + 1), 'targets': len(targets), 'start': str(x[0]), 'end': str(x[-1]), 'interpretation': 'Same sample index at successive rolling origins, one-step-ahead forecasts; not an unconditioned free-running trajectory.', 'precision': 'Viewer float32 exports; observed returns retained from the viewer.'}
    (DATA / 'full_paths_metadata.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
