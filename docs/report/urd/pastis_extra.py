"""Second pass over pastis24.zip for Chương 1: class pixels per fold, acquisition dates per tile, no-data share and a
bright-frame (cloud) proxy.

python docs/report/urd/pastis_extra.py pastis24.zip docs/report/urd/data/pastis_extra.json
"""
import json
import pickle
import sys
import zipfile
from collections import Counter, defaultdict

import numpy as np

N_LABELS = 20
NODATA = -10000
BRIGHT = 2000      # median of B2, B3, B4 above this (reflectance x 1e4) counts as a bright, likely cloudy, frame


def new_stats():
    return {'fold_pixels': defaultdict(lambda: np.zeros(N_LABELS, np.int64)), 'fold_windows': Counter(),
            'tile_doys': defaultdict(Counter), 'nodata': 0, 'values': 0, 'bright_frames': 0, 'frames': 0,
            'tile_bright': Counter(), 'tile_frames': Counter(), 'month_bright': Counter(), 'month_frames': Counter()}


def accumulate(s, sample, fold, tile):
    img, lab, doy = sample['img'], sample['labels'][0], np.asarray(sample['doy'])
    s['fold_pixels'][fold] += np.bincount(lab.ravel(), minlength=N_LABELS)[:N_LABELS]
    s['fold_windows'][fold] += 1
    s['tile_doys'][tile][tuple(int(d) for d in doy)] += 1
    s['nodata'] += int((img == NODATA).sum())
    s['values'] += img.size
    bright = np.median(img[:, :3].reshape(len(img), -1), axis=1) > BRIGHT
    s['bright_frames'] += int(bright.sum())
    s['frames'] += len(img)
    s['tile_bright'][tile] += int(bright.sum())
    s['tile_frames'][tile] += len(img)
    month = (np.datetime64('2019-01-01') + doy - 1).astype('datetime64[M]').astype(int) % 12 + 1
    s['month_bright'].update(month[bright].tolist())
    s['month_frames'].update(month.tolist())


def main(zip_path, out):
    z = zipfile.ZipFile(zip_path)
    fold_of = {}
    for k in range(1, 6):
        for p in z.read(f'PASTIS24_25parts/fold-paths/fold_{k}_paths.csv').decode().split():
            fold_of[p.rsplit('/', 1)[-1]] = k
    s = new_stats()
    names = [n for n in z.namelist() if n.endswith('.pickle')]
    for i, n in enumerate(names, 1):
        base = n.rsplit('/', 1)[-1]
        with z.open(n) as f:
            accumulate(s, pickle.load(f), fold_of.get(base, 0), base[0])   # trusted local dataset file
        if i % 10000 == 0:
            print(f'{i}/{len(names)}', flush=True)
    res = {'fold_pixels': {k: v.tolist() for k, v in sorted(s['fold_pixels'].items())},
           'fold_windows': dict(sorted(s['fold_windows'].items())),
           'tile_dates': {t: [{'doy': list(d), 'windows': c} for d, c in cnt.most_common()]
                          for t, cnt in sorted(s['tile_doys'].items())},
           'nodata_share': s['nodata'] / s['values'], 'bright_share': s['bright_frames'] / s['frames'],
           'tile_bright_share': {t: s['tile_bright'][t] / s['tile_frames'][t] for t in sorted(s['tile_frames'])},
           'month_bright_share': {m: s['month_bright'][m] / s['month_frames'][m] for m in sorted(s['month_frames'])},
           'bright_threshold': BRIGHT}
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    print(out, 'nodata', round(res['nodata_share'], 4), 'bright', round(res['bright_share'], 4))


if __name__ == '__main__':
    main(*sys.argv[1:3])
