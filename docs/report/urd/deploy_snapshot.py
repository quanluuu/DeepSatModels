"""Snapshot of the public deployment state for Chương 4: GitHub Actions runs and jobs, Release weights-v1, Docker Hub tags.

Only public, unauthenticated read endpoints are used.
python docs/report/urd/deploy_snapshot.py docs/report/urd/data/deploy.json
"""
import datetime as dt
import json
import sys
import urllib.request

REPO, HUB = 'quanluuu/DeepSatModels', 'quanluuu'
IMAGES = ('deepsat-api', 'deepsat-demo')


def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'report-script'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def minutes(start, end):
    t = [dt.datetime.fromisoformat(s.replace('Z', '+00:00')) for s in (start, end)]
    return round((t[1] - t[0]).total_seconds() / 60, 1)


def summarize(runs, tags, repos):
    out = {'runs': [], 'images': {}}
    for w in sorted(runs['workflow_runs'], key=lambda w: w['run_number']):
        out['runs'].append({'n': w['run_number'], 'event': w['event'], 'branch': w['head_branch'],
                            'ok': w['conclusion'] == 'success', 'start': w['run_started_at'][:16].replace('T', ' '),
                            'minutes': minutes(w['run_started_at'], w['updated_at']), 'sha': w['head_sha'][:7],
                            'title': w['display_title']})
    for name, t in tags.items():
        out['images'][name] = {'pulls': repos[name]['pull_count'],
                               'tags': [[x['name'], round(x['full_size'] / 2**20, 1), x['last_updated'][:10]]
                                        for x in t['results']]}
    return out


def jobs(run_id):
    """per-job and per-step durations (seconds) of one run"""
    res = []
    for j in get(f'https://api.github.com/repos/{REPO}/actions/runs/{run_id}/jobs')['jobs']:
        steps = [[s['name'], s['conclusion'], round(minutes(s['started_at'], s['completed_at']) * 60)]
                 for s in j['steps'] if s.get('completed_at') and not s['name'].startswith(('Post ', 'Set up job',
                                                                                            'Complete job'))]
        res.append({'name': j['name'], 'ok': j['conclusion'] == 'success',
                    'seconds': round(minutes(j['started_at'], j['completed_at']) * 60), 'steps': steps})
    return res


def main(out):
    runs = get(f'https://api.github.com/repos/{REPO}/actions/runs?per_page=100')
    tags = {n: get(f'https://hub.docker.com/v2/repositories/{HUB}/{n}/tags?page_size=50') for n in IMAGES}
    repos = {n: get(f'https://hub.docker.com/v2/repositories/{HUB}/{n}/') for n in IMAGES}
    res = summarize(runs, tags, repos)
    ids = {w['run_number']: w['id'] for w in runs['workflow_runs']}
    res['jobs'] = {n: jobs(ids[n]) for n in (3, 9)}       # the red run and the last push to main
    rel = get(f'https://api.github.com/repos/{REPO}/releases/tags/weights-v1')
    res['release'] = {'tag': rel['tag_name'], 'created': rel['created_at'][:10],
                      'assets': [[a['name'], a['size'], a['download_count']] for a in rel['assets']]}
    res['taken'] = dt.date.today().isoformat()
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    print(len(res['runs']), 'runs;', {n: v['pulls'] for n, v in res['images'].items()}, 'pulls')


if __name__ == '__main__':
    main(sys.argv[1])
