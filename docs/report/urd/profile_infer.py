"""CPU time of each stage of one TSViT_DINOv3 inference (Chương 3), on tests/fixtures/window.npz.

python docs/report/urd/profile_infer.py docs/report/urd/data/profile.json     (repo root; needs weights/)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

STAGES = ['backbone', 'to_patch_embedding', 'temporal_transformer', 'space_transformer', 'mlp_head']


def summarize(runs):
    """median ms per stage over runs (list of {stage: ms}), plus the part of the total outside the hooked stages"""
    med = {k: float(np.median([r[k] for r in runs])) for k in runs[0]}
    med['other'] = med['total'] - sum(med[s] for s in STAGES)
    return med


def main(out, n=10):
    sys.path.insert(0, str(Path(__file__).parents[3]))
    import torch
    from api.predictor import Predictor
    p = Predictor.from_env()
    times, start = {}, {}
    bb, ff = p.model.backbone, p.model.backbone.forward_features

    def timed_features(x):      # the model calls forward_features, which module hooks do not see
        t = time.perf_counter()
        out = ff(x)
        times['backbone'] = (time.perf_counter() - t) * 1000
        return out
    bb.forward_features = timed_features
    for name in STAGES[1:]:
        mod = getattr(p.model, name)
        mod.register_forward_pre_hook(lambda m, a, k=name: start.__setitem__(k, time.perf_counter()))
        mod.register_forward_hook(lambda m, a, o, k=name: times.__setitem__(k, (time.perf_counter() - start[k]) * 1000))
    with np.load('tests/fixtures/window.npz') as d:
        img, doy = d['img'], d['doy']
    p.predict(img, doy)                                     # warm-up, not counted
    runs = []
    for _ in range(n):
        t0 = time.perf_counter()
        p.predict(img, doy)
        runs.append(dict(times, total=(time.perf_counter() - t0) * 1000))
    res = summarize(runs) | {'runs': n, 'threads': torch.get_num_threads(), 'T': int(len(doy))}
    assert res['other'] >= 0, res
    Path(out).write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
