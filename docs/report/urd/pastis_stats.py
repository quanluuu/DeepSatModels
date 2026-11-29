"""Scan every PASTIS24 window in pastis24.zip and write the statistics used in Chương 1 of the URD report.

python docs/report/urd/pastis_stats.py pastis24.zip docs/report/urd/data/pastis_stats.json
"""
import json
import pickle
import sys
import zipfile
from collections import Counter

import numpy as np

N_LABELS = 20   # 0 background, 1..18 crops, 19 void


def new_stats():
    return {'windows': 0, 'pixels': np.zeros(N_LABELS, np.int64), 'windows_with_class': np.zeros(N_LABELS, np.int64),
            'seq_len': Counter(), 'over_60': 0, 'month': Counter(), 'doy_min': 366, 'doy_max': 0,
            'band_sum': np.zeros(10), 'band_sq': np.zeros(10), 'band_n': 0}


def accumulate(s, sample):
    img, lab, doy = sample['img'], sample['labels'][0], np.asarray(sample['doy'])
    counts = np.bincount(lab.ravel(), minlength=N_LABELS)[:N_LABELS]
    s['windows'] += 1
    s['pixels'] += counts
    s['windows_with_class'] += counts > 0
    s['seq_len'][len(doy)] += 1
    s['over_60'] += len(doy) > 60
    s['doy_min'] = min(s['doy_min'], int(doy.min()))
    s['doy_max'] = max(s['doy_max'], int(doy.max()))
    # doy is day of year (series wraps from 2018 into 2019); count acquisitions per calendar month 1..12
    s['month'].update(((np.datetime64('2019-01-01') + doy - 1).astype('datetime64[M]').astype(int) % 12 + 1).tolist())
    x = img.astype(np.float64)
    s['band_sum'] += x.sum(axis=(0, 2, 3))
    s['band_sq'] += (x * x).sum(axis=(0, 2, 3))
    s['band_n'] += x.shape[0] * x.shape[2] * x.shape[3]


def summary(s):
    mean = s['band_sum'] / s['band_n']
    std = np.sqrt(np.maximum(s['band_sq'] / s['band_n'] - mean ** 2, 0))
    total = s['pixels'].sum()
    return {'windows': s['windows'], 'pixels': s['pixels'].tolist(),
            'class_share': (s['pixels'] / total).round(6).tolist(),
            'windows_with_class': s['windows_with_class'].tolist(),
            'seq_len': dict(sorted(s['seq_len'].items())), 'over_60': s['over_60'],
            'doy_min': s['doy_min'], 'doy_max': s['doy_max'], 'month': dict(sorted(s['month'].items())),
            'band_mean': mean.round(1).tolist(), 'band_std': std.round(1).tolist()}


def main(zip_path, out):
    z = zipfile.ZipFile(zip_path)
    folds = {n.rsplit('/', 1)[1]: len(z.read(n).split()) for n in z.namelist() if n.endswith('.csv')}
    s = new_stats()
    names = [n for n in z.namelist() if n.endswith('.pickle')]
    for i, n in enumerate(names, 1):
        with z.open(n) as f:
            accumulate(s, pickle.load(f))   # trusted local dataset file, not user upload
        if i % 5000 == 0:
            print(f'{i}/{len(names)}', flush=True)
    res = summary(s) | {'fold_files': folds}
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    print(f'{out}: {res["windows"]} windows')


if __name__ == '__main__':
    main(*sys.argv[1:3])
