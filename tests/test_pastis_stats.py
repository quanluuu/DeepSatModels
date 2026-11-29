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
