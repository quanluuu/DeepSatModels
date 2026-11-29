"""Figures for Chương 4 from data/deploy.json and the k6 summaries in docs/report/ and docs/report/qa/.

python docs/report/urd/figures_ch4.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
IMG = HERE / 'img'
INK, MUTED, GRID, ACCENT, SECOND, BAD = '#111111', '#555555', '#e3e6ea', '#1f4e79', '#c0504d', '#b42318'
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200})


def save(fig, name):
    fig.savefig(IMG / name, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(name)


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def ci_runs(d):
    runs = d['runs']
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = range(len(runs))
    ax.bar(x, [r['minutes'] for r in runs], color=[ACCENT if r['ok'] else BAD for r in runs], width=0.6)
    for i, r in enumerate(runs):
        ax.text(i, r['minutes'] + 0.12, f"{r['minutes']:.1f}" + ('' if r['ok'] else '\nđỏ'), ha='center', fontsize=8.5,
                color=INK)
    ax.set_xticks(list(x), [f"#{r['n']}\n{'PR' if r['event'] == 'pull_request' else 'push'}" for r in runs],
                  fontsize=8.5)
    ax.set_ylabel('Thời gian (phút)'), ax.set_ylim(0, 7)
    grid(ax)
    save(fig, 'ch4-ci-runs.png')


def docker_steps(d):
    job = next(j for j in d['jobs']['9'] if j['name'] == 'docker')
    steps = [s for s in job['steps'] if s[2] >= 1]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = range(len(steps))
    ax.barh(list(y), [s[2] for s in steps], color=ACCENT, height=0.6)
    ax.set_yticks(list(y), [s[0] for s in steps], fontsize=9)
    ax.invert_yaxis()
    for i, s in enumerate(steps):
        ax.text(s[2] + 2, i, f'{s[2]} s', va='center', fontsize=9, color=INK)
    ax.set_xlabel(f"Thời gian (s); cả job docker: {job['seconds']} s"), ax.set_xlim(0, 175)
    grid(ax, 'x')
    save(fig, 'ch4-docker-steps.png')


def k6():
    # four measurements of the same plan (5 VUs x 2 min, one window), read from the k6 summary exports
    names = ['Lần 1\n(03/11)', 'Lần 2: hủy future\n(03/11)', 'Lần 3: trước sửa ATK\n(14/11)', 'Lần 4: giới hạn 5\n(15/11)']
    files = ['k6-summary-run1.json', 'k6-summary.json', 'qa/k6-summary.json', 'qa/k6-summary-after.json']
    m = [json.loads((HERE.parent / f).read_text(encoding='utf-8'))['metrics']['http_req_duration'] for f in files]
    p50, p95 = [x['med'] / 1000 for x in m], [x['p(95)'] / 1000 for x in m]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = range(4)
    ax.bar([i - 0.18 for i in x], p50, width=0.34, color=ACCENT, label='p50')
    ax.bar([i + 0.18 for i in x], p95, width=0.34, color=SECOND, label='p95')
    for i in x:
        ax.text(i - 0.18, p50[i] + 0.2, f'{p50[i]:.2f}', ha='center', fontsize=8.5, color=INK)
        ax.text(i + 0.18, p95[i] + 0.2, f'{p95[i]:.2f}', ha='center', fontsize=8.5, color=INK)
    ax.axhline(5, color=INK, linewidth=1, linestyle='--')
    ax.text(3.45, 5.15, 'tiêu chí p95 < 5 s', fontsize=9, color=INK, ha='right')
    ax.set_xticks(list(x), names, fontsize=8.5), ax.set_ylabel('Thời gian phản hồi (s)'), ax.set_ylim(0, 11.5)
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    grid(ax)
    save(fig, 'ch4-k6.png')


if __name__ == '__main__':
    data = json.loads((HERE / 'data/deploy.json').read_text(encoding='utf-8'))
    ci_runs(data)
    docker_steps(data)
    k6()
