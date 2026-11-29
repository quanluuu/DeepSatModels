"""Minimal Python client for POST /predict, listed in Chương 4 of the URD report.

python docs/report/urd/client_example.py http://localhost:8000 tests/fixtures/window.npz
"""
import sys
import time
from pathlib import Path

import httpx


class BadWindow(ValueError):
    """the API refused the file (413 or 422); the message says what to fix"""


def predict(client, path, retries=3):
    """JSON result for one .npz window; waits and retries on 503, raises BadWindow on 413/422"""
    data = Path(path).read_bytes()
    for _ in range(retries + 1):
        r = client.post('/predict', files={'file': (Path(path).name, data)})
        if r.status_code != 503:
            break
        time.sleep(int(r.headers.get('Retry-After', 10)))   # the server says when a slot frees up
    if r.status_code in (413, 422):
        raise BadWindow(r.json()['detail'])
    r.raise_for_status()                                    # 503 after every retry, or anything unexpected
    return r.json()


if __name__ == '__main__':
    with httpx.Client(base_url=sys.argv[1], timeout=60) as c:
        body = predict(c, sys.argv[2])
    print(body['status'], body['confidence'], body.get('message', ''))
    for name, ha in sorted((body['area_ha'] or {}).items(), key=lambda kv: -kv[1]):
        print(f'{ha:8.2f} ha  {name}')
