import json
import sys
from collections import defaultdict

tot = defaultdict(lambda: defaultdict(float))
keys_seen = defaultdict(set)
for path in sys.argv[1:]:
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        if r.get('state') != 'ok':
            continue
        u = r.get('usage') or {}
        route = r['route']
        keys_seen[route].update(u.keys())
        tot[route]['n'] += 1
        tot[route]['prompt'] += u.get('prompt_tokens', 0) or 0
        tot[route]['completion'] += u.get('completion_tokens', 0) or 0
        tot[route]['hit'] += u.get('prompt_cache_hit_tokens', 0) or 0
        tot[route]['miss'] += u.get('prompt_cache_miss_tokens', 0) or 0
        if isinstance(u.get('cost'), (int, float)):
            tot[route]['or_cost'] += u['cost']
for route, d in tot.items():
    print(route, {k: round(v, 6) for k, v in d.items()}, sorted(keys_seen[route]))
o = tot['official']
off = o['hit'] * 0.003e-6 + o['miss'] * 0.15e-6 + o['completion'] * 0.60e-6
print('official cost off-peak $%.4f  peak $%.4f' % (off, 2 * off))
