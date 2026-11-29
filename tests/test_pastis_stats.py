"""Self-check for docs/report/urd/pastis_stats.py aggregation (numbers in Chương 1 come from it)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('pastis_stats', Path(__file__).parents[1] / 'docs/report/urd/pastis_stats.py')
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)


def sample(t, cls, doy0=1):
    labels = np.zeros((3, 24, 24), np.uint8)
    labels[0] = cls
    return {'img': np.full((t, 10, 24, 24), 100, np.int16), 'labels': labels,
            'doy': np.arange(doy0, doy0 + t * 10, 10)}


def test_accumulate_counts():
    s = ps.new_stats()
    ps.accumulate(s, sample(43, 2))
    ps.accumulate(s, sample(61, 19, doy0=200))
    assert s['windows'] == 2
    assert s['pixels'][2] == 576 and s['pixels'][19] == 576
    assert s['seq_len'][43] == 1 and s['seq_len'][61] == 1
    assert s['over_60'] == 1
    assert s['band_sum'][0] == 100 * 576 * (43 + 61)
    assert s['windows_with_class'][2] == 1


def test_summary_shares():
    s = ps.new_stats()
    ps.accumulate(s, sample(10, 2))
    ps.accumulate(s, sample(10, 0))
    out = ps.summary(s)
    assert out['class_share'][2] == 0.5
    assert out['band_mean'][0] == 100.0 and out['band_std'][0] == 0.0


xs = importlib.util.spec_from_file_location('pastis_extra', Path(__file__).parents[1] / 'docs/report/urd/pastis_extra.py')
px = importlib.util.module_from_spec(xs)
xs.loader.exec_module(px)


def test_extra_accumulate_by_fold_and_tile():
    s = px.new_stats()
    a = sample(4, 2)
    a['img'][0, 0, 0, 0] = -10000                     # one no-data value
    a['img'][1, :3] = 3000                            # frame 1: bright RGB, a cloud proxy hit
    px.accumulate(s, a, fold=5, tile='1')
    px.accumulate(s, sample(4, 3), fold=1, tile='2')
    assert s['fold_pixels'][5][2] == 576 and s['fold_pixels'][1][3] == 576
    assert s['nodata'] == 1 and s['values'] == 2 * 4 * 10 * 576
    assert s['bright_frames'] == 1 and s['frames'] == 8
    assert s['tile_doys']['1'] == {(1, 11, 21, 31): 1}
