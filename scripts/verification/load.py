"""Load the 48-suffix follow-up samples into a count tensor, replicating the frozen parser."""
import json
import re
import sys
from collections import Counter
from itertools import product

import numpy as np

OPENERS = (
    'Amber lamps dimmed before dawn.', 'A courier waited beside the gate.',
    'The lighthouse keeper opened a notebook.', 'Two visitors crossed the empty courtyard.',
    'A train passed through the valley.', 'The old kitchen clock had stopped.',
    'A blue kite drifted above the pond.', 'The librarian found an empty envelope.',
)
WORDS = ('cat', 'dog', 'fox', 'owl')
SUFFIXES = tuple(product(('pale', 'dark', 'bright', 'faded'), ('blue', 'red', 'green'),
                         ('silk', 'iron'), ('badge', 'ribbon')))
ROUTES = ('official', 'deepinfra')


def target(a, b):
    return OPENERS[a] + ' ' + ' '.join(SUFFIXES[b])


def load(path):
    counts = np.zeros((2, 8, 48, 2, 4, 4), dtype=int)  # route, opener, suffix, history, order, word
    stats = Counter()
    models = Counter()
    providers = Counter()
    finishes = Counter()
    ids = set()
    invalid_examples = []
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        assert r['id'] not in ids
        ids.add(r['id'])
        route = r['route']
        stats[(route, r['state'])] += 1
        if r['state'] != 'ok':
            continue
        models[(route, r.get('model'))] += 1
        providers[(route, r.get('provider'))] += 1
        finishes[(route, r.get('finish'))] += 1
        if r['finish'] != 'stop' or r['refusal'] or r['reasoning_observed']:
            stats[(route, 'excluded_flags')] += 1
            continue
        a, b = r['opener'], r['suffix']
        m = re.fullmatch(re.escape(target(a, b)) + r' (cat|dog|fox|owl)[.!]?', r['text'].strip())
        if not m:
            stats[(route, 'invalid_format')] += 1
            if len(invalid_examples) < 12:
                invalid_examples.append((route, r['text'][:120]))
            continue
        stats[(route, 'valid')] += 1
        counts[ROUTES.index(route), a, b, r['history'], r['order'], WORDS.index(m[1])] += 1
    return counts, dict(stats=stats, models=models, providers=providers, finishes=finishes,
                        n_ids=len(ids), invalid_examples=invalid_examples)


if __name__ == '__main__':
    counts, info = load(sys.argv[1])
    np.save(sys.argv[2], counts)
    for k, v in info.items():
        if isinstance(v, Counter):
            print(k, dict(sorted(v.items(), key=lambda kv: str(kv[0]))))
        else:
            print(k, v)
    n = counts.sum(-1)
    print('valid by route', n.sum(axis=(1, 2, 3, 4)).tolist(), 'total', int(n.sum()))
    print('min valid per (route,opener,suffix,history,order)', int(n.min()))
    print('cells below 4 by history', (n < 4).sum(axis=(0, 1, 2, 4)).tolist())
    usage_note = 'see cost.py'
