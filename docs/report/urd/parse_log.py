"""Training curves of run T9 from the Kaggle notebook log (train loss every 250 steps, eval every 2000, test at the end).

python docs/report/urd/parse_log.py ignore/notebook5df11d2724.log docs/report/urd/data/t9_training.json
"""
import json
import re
import sys

TRAIN = re.compile(r'^([\d.]+)s \d+ abs_step: (\d+), epoch: (\d+), step: +\d+, loss: ([\d.]+)')
EVAL = re.compile(r'^([\d.]+)s \d+ Mean \(micro\) Evaluation metrics \(micro/macro\), loss: ([\d.]+), '
                  r'iou: ([\d.]+)/([\d.]+), accuracy: ([\d.]+)/([\d.]+)')


def parse(text):
    out, step, test_next = {'train': [], 'eval': [], 'test': None}, 0, False
    for line in text.splitlines():
        if m := TRAIN.match(line):
            t, step, epoch, loss = float(m[1]), int(m[2]), int(m[3]), float(m[4])
            out['train'].append({'step': step, 'epoch': epoch, 'loss': loss, 't': t})
        elif 'test split metrics' in line:
            test_next = True
        elif m := EVAL.match(line):
            row = {'step': step, 't': float(m[1]), 'loss': float(m[2]), 'micro_iou': float(m[3]),
                   'miou': float(m[4]), 'oa': float(m[5]), 'macro_acc': float(m[6])}
            if test_next:
                out['test'] = row
            else:
                out['eval'].append(row)
    return out


if __name__ == '__main__':
    res = parse(open(sys.argv[1], encoding='utf-8', errors='replace').read())
    with open(sys.argv[2], 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    print(len(res['train']), 'train points,', len(res['eval']), 'evals, test', res['test'])
