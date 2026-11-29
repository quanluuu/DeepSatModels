"""Figures for Chương 1 from real data: data/pastis_stats.json, pastis24.zip and app/data/demo_patches.npz.

python docs/report/urd/figures_ch1.py pastis24.zip
"""
import json
import pickle
import sys
import zipfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(ROOT))
from app.demo_core import CLASS_NAMES, PALETTE, to_rgb_uint8  # noqa: E402  product palette, same as the demo app

HERE = Path(__file__).parent
IMG = HERE / 'img'
INK, MUTED, GRID, ACCENT = '#111111', '#555555', '#e3e6ea', '#1f4e79'
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200})
STATS = json.loads((HERE / 'data/pastis_stats.json').read_text(encoding='utf-8'))
MONTHS = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12']
B4, B8 = 2, 6   # PASTIS band order B2 B3 B4 B5 B6 B7 B8 B8A B11 B12


def save(fig, name):
    fig.savefig(IMG / name, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(name)


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def class_distribution():
    share = np.array(STATS['class_share'][:19]) * 100
    void = STATS['class_share'][19] * 100
    order = np.argsort(share)
    fig, ax = plt.subplots(figsize=(6.3, 5.2))
    ax.barh(range(19), share[order], color=PALETTE[order] / 255, edgecolor=MUTED, linewidth=0.4, height=0.75)
    ax.set_yticks(range(19), [f'{i}. {CLASS_NAMES[i]}' for i in order])
    for y, i in enumerate(order):
        ax.text(share[i] + 0.4, y, f'{share[i]:.2f}%', va='center', fontsize=9, color=INK)
    ax.set_xlabel(f'Tỉ lệ pixel (%) — nhãn void (19) chiếm thêm {void:.2f}%')
    ax.set_xlim(0, share.max() * 1.15)
    grid(ax, 'x')
    save(fig, 'ch1-class-share.png')


def months():
    m = STATS['month']
    vals = [m.get(str(k), 0) / STATS['windows'] for k in range(1, 13)]
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ax.bar(MONTHS, vals, color=ACCENT, width=0.6)
    ax.set_ylabel('Số ảnh / cửa sổ')
    for x, v in enumerate(vals):
        ax.text(x, v + 0.05, f'{v:.1f}', ha='center', fontsize=9, color=INK)
    grid(ax)
    save(fig, 'ch1-months.png')


def time_series(z):
    """one demo window through the season: 8 dates + label map"""
    d = pickle.load(z.open('PASTIS24_25parts/pickle24x24/10082_12.pickle'))
    img, doy, lab = d['img'], d['doy'], d['labels'][0]
    idx = np.linspace(0, len(doy) - 1, 8).astype(int)
    fig, axs = plt.subplots(1, 9, figsize=(6.6, 1.25))
    for ax, i in zip(axs, idx):
        ax.imshow(to_rgb_uint8(img[i]), interpolation='nearest')
        ax.set_title(f'ngày {doy[i]}', fontsize=8)
    axs[-1].imshow(PALETTE[np.minimum(lab, 18)], interpolation='nearest')
    axs[-1].set_title('nhãn', fontsize=8)
    for ax in axs:
        ax.set_xticks([]), ax.set_yticks([])
    save(fig, 'ch1-time-series.png')


def ndvi(z, n=3000, classes=(1, 2, 3, 4, 5, 7)):
    """mean NDVI per class over the season, on n evenly spaced windows"""
    names = [x for x in z.namelist() if x.endswith('.pickle')][::max(1, 60825 // n)]
    tot = {c: np.zeros(367) for c in classes}
    cnt = {c: np.zeros(367) for c in classes}
    for name in names:
        d = pickle.load(z.open(name))   # trusted local dataset file
        img, doy, lab = d['img'].astype(np.float32), np.asarray(d['doy']), d['labels'][0]
        b4, b8 = img[:, B4], img[:, B8]
        valid = (b4 > 0) & (b8 > 0)          # drops PASTIS no-data (-10000)
        v = np.where(valid, (b8 - b4) / np.where(valid, b8 + b4, 1), 0)
        for c in classes:
            m = valid & (lab == c)           # (T, H, W)
            n = m.sum(axis=(1, 2))
            if n.any():
                np.add.at(tot[c], doy, (v * m).sum(axis=(1, 2)))
                np.add.at(cnt[c], doy, n)
    # data2windows.py sorts frames by day of year, so autumn 2018 and autumn 2019 share one calendar axis
    order = np.arange(1, 367)
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    for c in classes:
        ok = cnt[c][order] > 0
        x = np.arange(len(order))[ok]
        y = tot[c][order][ok] / cnt[c][order][ok]
        y = np.convolve(y, np.ones(5) / 5, mode='same')
        ax.plot(x[2:-2], y[2:-2], color=PALETTE[c] / 255, linewidth=2, label=CLASS_NAMES[c],
                linestyle='--' if c in (3, 7) else '-')   # spring crops dashed: not colour alone
    ticks = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    ax.set_xticks(ticks, MONTHS)
    ax.set_ylabel('NDVI trung bình')
    ax.legend(fontsize=9, frameon=False, ncol=3, loc='upper left')
    grid(ax)
    save(fig, 'ch1-ndvi.png')
    return len(names)


if __name__ == '__main__':
    IMG.mkdir(exist_ok=True)
    class_distribution()
    months()
    z = zipfile.ZipFile(sys.argv[1])
    time_series(z)
    print('ndvi windows:', ndvi(z))
