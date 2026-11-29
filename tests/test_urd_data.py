"""Self-checks for the URD report data scripts (Chương 3 numbers come from them)."""
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).parents[1] / 'docs/report/urd'


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LOG = """3435.3s 70 abs_step: 250, epoch: 1, step:   250, loss: 3.0047824, batch_iou: 0.1, batch accuracy: 0.2
3435.3s 79 Mean (micro) Evaluation metrics (micro/macro), loss: 0.6218812, iou: 0.6424/0.4597, \
accuracy: 0.7823/0.5642, precision: 0.7823/0.6760, recall: 0.7823/0.5642, F1: 0.7823/0.5945, unique pred labels: [0]
35986.9s 227 test split metrics for models/x/best.pth
36286.4s 231 Mean (micro) Evaluation metrics (micro/macro), loss: 0.7906463, iou: 0.6605/0.5393, \
accuracy: 0.7955/0.6552, precision: 0.7955/0.7084, recall: 0.7955/0.6552, F1: 0.7955/0.6742, unique pred labels: [0]
"""


def test_parse_log_splits_train_eval_test():
    out = load('parse_log').parse(LOG)
    assert out['train'] == [{'step': 250, 'epoch': 1, 'loss': 3.0047824, 't': 3435.3}]
    assert len(out['eval']) == 1 and out['eval'][0]['miou'] == 0.4597 and out['eval'][0]['oa'] == 0.7823
    assert out['eval'][0]['step'] == 250        # eval belongs to the last logged train step
    assert out['test']['miou'] == 0.5393 and out['test']['oa'] == 0.7955 and out['test']['loss'] == 0.7906463


def test_metrics_from_confusion():
    cm = np.array([[3, 1, 0], [0, 2, 0], [0, 0, 0]])     # class 2 never appears: IoU undefined, left out of mIoU
    m = load('eval_classes').metrics(cm)
    assert m['oa'] == 5 / 6
    assert m['iou'][0] == 3 / 4 and m['iou'][1] == 2 / 3 and m['iou'][2] is None
    assert m['miou'] == (3 / 4 + 2 / 3) / 2


def test_window_accuracy_ignores_void():
    label = np.array([[0, 1], [19, 19]])
    pred = np.array([[0, 2], [5, 5]])
    assert load('eval_classes').window_accuracy(label, pred) == 0.5
    assert load('eval_classes').window_accuracy(np.full((2, 2), 19), pred) is None


def test_deploy_summary():
    runs = {'workflow_runs': [{'run_number': 3, 'event': 'pull_request', 'head_branch': 'ci-cd', 'conclusion': 'failure',
                               'run_started_at': '2026-11-03T16:32:00Z', 'updated_at': '2026-11-03T16:37:12Z',
                               'head_sha': '08bb277aaaa', 'display_title': 'ci: docker job'}]}
    tags = {'results': [{'name': 'latest', 'full_size': 592830927, 'last_updated': '2026-11-14T04:51:58Z'}]}
    out = load('deploy_snapshot').summarize(runs, {'deepsat-api': tags}, {'deepsat-api': {'pull_count': 212}})
    assert out['runs'] == [{'n': 3, 'event': 'pull_request', 'branch': 'ci-cd', 'ok': False, 'start': '2026-11-03 16:32',
                            'minutes': 5.2, 'sha': '08bb277', 'title': 'ci: docker job'}]
    assert out['images']['deepsat-api'] == {'pulls': 212, 'tags': [['latest', 565.4, '2026-11-14']]}
