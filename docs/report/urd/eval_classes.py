"""Per-class IoU, confusion matrix and confidence of the real model on the 300 fold 5 windows used by TC-06.

python docs/report/urd/eval_classes.py docs/report/urd/data/eval300.json     (repo root; needs weights/ and the fixture)
"""
import json
import sys
from pathlib import Path

import numpy as np

N, VOID = 19, 19


def metrics(cm):
    """overall accuracy, per-class IoU (None when a class is neither labelled nor predicted) and their mean"""
    cm = np.asarray(cm, dtype=np.float64)
    tp, union = np.diag(cm), cm.sum(0) + cm.sum(1) - np.diag(cm)
    iou = [float(t / u) if u else None for t, u in zip(tp, union)]
    valid = [x for x in iou if x is not None]
    return {'oa': float(tp.sum() / cm.sum()), 'iou': iou, 'miou': float(np.mean(valid))}


def window_accuracy(label, pred):
    """share of labelled (non-void) pixels predicted right; None when the window has no labelled pixel"""
    keep = label != VOID
    return float((pred[keep] == label[keep]).mean()) if keep.any() else None


def main(out):
    sys.path.insert(0, str(Path(__file__).parents[3]))   # repo root, for api/ and models/
    import torch
    from api.predictor import Predictor
    torch.manual_seed(0)
    p = Predictor.from_env()
    cm, conf, acc = np.zeros((N, N), np.int64), [], []
    with np.load('tests/fixtures/eval_windows.npz') as d:
        n = len(d.files) // 3
        for i in range(n):
            img, doy, label = d['img_%d' % i], d['doy_%d' % i], d['label_%d' % i]
            pred, c = p.predict(img, doy)
            keep = label != VOID
            cm += np.bincount(N * label[keep].astype(np.int64) + pred[keep], minlength=N * N).reshape(N, N)
            conf.append(c)
            acc.append(window_accuracy(label, pred))
    res = metrics(cm) | {'windows': n, 'cm': cm.tolist(), 'confidence': [round(c, 4) for c in conf],
                         'window_acc': [None if a is None else round(a, 4) for a in acc],
                         'support': cm.sum(1).tolist()}
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f)
    print(f"{n} windows: OA {res['oa']:.4f}, mIoU {res['miou']:.4f}")


if __name__ == '__main__':
    main(sys.argv[1])
