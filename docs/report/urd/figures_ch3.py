"""Figures for Chương 3 from data/t9_training.json, data/eval300.json and the QA evidence (ATK-01/02).

python docs/report/urd/figures_ch3.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[3]))
from app.demo_core import CLASS_NAMES, PALETTE  # noqa: E402  product palette, same as the demo app

HERE = Path(__file__).parent
IMG = HERE / 'img'
INK, MUTED, GRID, ACCENT, SECOND = '#111111', '#555555', '#e3e6ea', '#1f4e79', '#c0504d'
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200})
STEPS_PER_EPOCH = 758


def save(fig, name):
    fig.savefig(IMG / name, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(name)


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def learning_curves(t9):
    tr, ev = t9['train'], t9['eval']
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9))
    a.plot([r['step'] for r in tr], [r['loss'] for r in tr], color=ACCENT, linewidth=1.5, label='Huấn luyện')
    a.plot([r['step'] for r in ev], [r['loss'] for r in ev], color=SECOND, linewidth=2, marker='o', markersize=4,
           label='Eval (fold 4)')
    a.set_xlabel('Bước'), a.set_ylabel('Loss'), a.legend(frameon=False, fontsize=9)
    best = max(ev, key=lambda r: r['miou'])
    b.plot([r['step'] for r in ev], [r['miou'] * 100 for r in ev], color=ACCENT, marker='o', markersize=4,
           linewidth=2, label='mIoU')
    b.plot([r['step'] for r in ev], [r['oa'] * 100 for r in ev], color=SECOND, marker='s', markersize=4,
           linewidth=2, linestyle='--', label='OA')
    b.annotate(f"best.pth: mIoU {best['miou'] * 100:.2f}%\nbước {best['step']}", (best['step'], best['miou'] * 100),
               xytext=(best['step'] - 11000, best['miou'] * 100 + 9), fontsize=9,
               arrowprops={'arrowstyle': '->', 'color': MUTED})
    b.set_xlabel('Bước'), b.set_ylabel('Eval (%)'), b.legend(frameon=False, fontsize=9, loc='center right')
    for ax in (a, b):
        grid(ax)
        sec = ax.secondary_xaxis('top', functions=(lambda s: s / STEPS_PER_EPOCH, lambda e: e * STEPS_PER_EPOCH))
        sec.set_xlabel('Epoch', fontsize=9)
    fig.tight_layout()
    save(fig, 'ch3-learning-curves.png')


def per_class_iou(ev):
    iou = np.array([np.nan if x is None else x * 100 for x in ev['iou']])
    support = np.array(ev['support'])
    order = np.argsort(-np.nan_to_num(iou, nan=-1))
    fig, ax = plt.subplots(figsize=(6.3, 5.2))
    y = np.arange(19)
    ax.barh(y, np.nan_to_num(iou[order]), color=PALETTE[order] / 255, edgecolor=MUTED, linewidth=0.4, height=0.75)
    ax.set_yticks(y, [f'{i}. {CLASS_NAMES[i]}' for i in order])
    ax.invert_yaxis()
    for k, i in enumerate(order):
        label = 'không có pixel' if np.isnan(iou[i]) else f'{iou[i]:.1f}%  (n = {support[i]:,})'.replace(',', '.')
        ax.text(np.nan_to_num(iou[i]) + 1, k, label, va='center', fontsize=8.5, color=INK)
    ax.axvline(ev['miou'] * 100, color=INK, linewidth=1, linestyle='--')
    ax.text(ev['miou'] * 100 + 1, 18.6, f"mIoU {ev['miou'] * 100:.1f}%", fontsize=9, color=INK)
    ax.set_xlim(0, 112), ax.set_xlabel('IoU (%) trên 300 cửa sổ fold 5; n = số pixel có nhãn')
    grid(ax, 'x')
    save(fig, 'ch3-iou-per-class.png')


def confusion(ev):
    cm = np.array(ev['cm'], dtype=float)
    rows = cm.sum(1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0) * 100
    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    im = ax.imshow(norm, cmap='Blues', vmin=0, vmax=100)
    ax.set_xticks(range(19), range(19), fontsize=8), ax.set_yticks(range(19), range(19), fontsize=8)
    ax.set_xlabel('Lớp dự đoán'), ax.set_ylabel('Lớp thật')
    for i in range(19):
        for j in range(19):
            if norm[i, j] >= 5:
                ax.text(j, i, f'{norm[i, j]:.0f}', ha='center', va='center', fontsize=6.5,
                        color='white' if norm[i, j] > 55 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label('% pixel của lớp thật', fontsize=9)
    save(fig, 'ch3-confusion.png')


def confidence(ev):
    """window accuracy against window confidence: does the 0.80 threshold separate good maps from bad ones?"""
    c = np.array(ev['confidence'])
    acc = np.array([np.nan if a is None else a * 100 for a in ev['window_acc']])
    ok = ~np.isnan(acc)
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    ax.scatter(c[ok], acc[ok], s=14, color=ACCENT, alpha=0.7, linewidths=0)
    ax.axvline(0.80, color=INK, linewidth=1.2, linestyle='--')
    lo, hi = ok & (c < 0.8), ok & (c >= 0.8)
    ax.text(0.605, 4, f'UNCERTAIN: {lo.sum()} cửa sổ\naccuracy TB {acc[lo].mean():.1f}%', fontsize=9, color=INK)
    ax.text(0.815, 4, f'OK: {hi.sum()} cửa sổ\naccuracy TB {acc[hi].mean():.1f}%', fontsize=9, color=INK)
    ax.set_xlabel('confidence của cửa sổ'), ax.set_ylabel('Accuracy của cửa sổ (%)')
    ax.set_xlim(0.6, 1.0), ax.set_ylim(0, 102)
    grid(ax, 'both')
    save(fig, 'ch3-confidence.png')


def window_hist(ev):
    """how window accuracy is spread over the 300 windows: the mean hides a long tail of bad windows"""
    acc = np.array([a * 100 for a in ev['window_acc'] if a is not None])
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ax.hist(acc, bins=np.arange(0, 105, 5), color=ACCENT, edgecolor='white', linewidth=1)
    ax.axvline(np.median(acc), color=INK, linewidth=1.2, linestyle='--')
    ax.text(np.median(acc) - 1, ax.get_ylim()[1] * 0.92, f'trung vị {np.median(acc):.1f}%', ha='right', fontsize=9)
    ax.set_xlabel('Accuracy của cửa sổ (%)'), ax.set_ylabel('Số cửa sổ')
    grid(ax)
    save(fig, 'ch3-window-hist.png')


def attacks():
    # ATK-01/02 on 20 fold 5 windows, eps = 0.03 x band std (docs/report/qa/junit-attack-after.xml)
    names, acc = ['Sạch', 'Nhiễu ngẫu nhiên ±ε', 'FGSM', 'PGD (10 bước)'], [80.8, 71.4, 57.1, 12.3]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.bar(names, acc, color=ACCENT, width=0.55)
    for x, v in enumerate(acc):
        ax.text(x, v + 1.5, f'{v:.1f}%', ha='center', fontsize=10, color=INK)
    ax.set_ylabel('Accuracy (%)'), ax.set_ylim(0, 95)
    grid(ax)
    save(fig, 'ch3-attacks.png')


if __name__ == '__main__':
    learning_curves(json.loads((HERE / 'data/t9_training.json').read_text(encoding='utf-8')))
    ev = json.loads((HERE / 'data/eval300.json').read_text(encoding='utf-8'))
    per_class_iou(ev)
    confusion(ev)
    confidence(ev)
    window_hist(ev)
    attacks()
