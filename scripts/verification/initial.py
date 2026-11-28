"""Replication check on the independent 12-suffix run with a route-label permutation null."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

OPENERS = (
    'Amber lamps dimmed before dawn.', 'A courier waited beside the gate.',
    'The lighthouse keeper opened a notebook.', 'Two visitors crossed the empty courtyard.',
    'A train passed through the valley.', 'The old kitchen clock had stopped.',
    'A blue kite drifted above the pond.', 'The librarian found an empty envelope.',
)
SUFFIXES = (
    ('soft', 'white', 'velvet', 'marker'), ('warm', 'black', 'paper', 'button'),
    ('small', 'green', 'copper', 'circle'), ('bright', 'silver', 'glass', 'token'),
    ('cold', 'blue', 'wooden', 'ribbon'), ('pale', 'gold', 'cotton', 'ticket'),
    ('light', 'red', 'linen', 'square'), ('deep', 'brown', 'leather', 'badge'),
    ('faint', 'gray', 'stone', 'arrow'), ('clear', 'pink', 'plastic', 'label'),
    ('dark', 'purple', 'metal', 'symbol'), ('thin', 'cream', 'rubber', 'stamp'),
)
WORDS = ('river', 'garden', 'forest', 'ocean')

# counts[route, opener, suffix, repeat, trial, word]; each (opener,suffix,repeat,trial) is one prompt
c = np.zeros((2, 8, 12, 2, 32, 4), dtype=int)
for line in open(sys.argv[1], encoding='utf-8'):
    r = json.loads(line)
    if r.get('stage') != 'main' or r['state'] != 'ok' or r.get('finish') != 'stop' or r.get('reasoning_observed'):
        continue
    phrase = ' '.join(SUFFIXES[r['suffix']])
    m = re.fullmatch(rf'{re.escape(OPENERS[r["opener"]])} {phrase} ({"|".join(WORDS)})[.!]?', r['text'].strip())
    if m:
        c[('official', 'deepinfra').index(r['route']), r['opener'], r['suffix'], r['repeat'], r['trial'],
          WORDS.index(m[1])] += 1
print('valid per route', c.sum(axis=(1, 2, 3, 4, 5)).tolist())
tot = c.sum(axis=(1, 2, 3, 4))
print('word shares official', np.round(tot[0] / tot[0].sum(), 3), 'deepinfra', np.round(tot[1] / tot[1].sum(), 3))

EVEN, ODD = [0, 2, 4, 6], [1, 3, 5, 7]


def stat(cc, hist):
    x = cc[:, :, :, hist] if hist is not None else cc
    n = x.sum(axis=(-2, -1)) if hist is not None else x.sum(axis=(-3, -2, -1))
    if hist is not None:
        rates = x.sum(axis=-2) / np.maximum(n[..., None], 1)  # route, opener, suffix, word
    else:
        rates = x.sum(axis=(-3, -2)) / np.maximum(n[..., None], 1)
    d = rates[0] - rates[1]
    f = [d[ix].mean(axis=0) for ix in (EVEN, ODD)]
    f = [v - v.mean(axis=0) for v in f]
    return float((f[0] * f[1]).sum())


both = c.sum(-1)  # route, opener, suffix, repeat, trial -> 0/1
paired = (both[0] == 1) & (both[1] == 1)
print('paired prompts (both routes valid)', int(paired.sum()))
rng = np.random.default_rng(3)
obs = {h: stat(c, h) for h in (0, 1, None)}
null = {h: [] for h in obs}
for _ in range(int(sys.argv[2])):
    swap = (rng.random(paired.shape) < 0.5) & paired
    cc = c.copy()
    cc[0][swap], cc[1][swap] = c[1][swap], c[0][swap]
    for h in obs:
        null[h].append(stat(cc, h))
for h, v in obs.items():
    arr = np.array(null[h])
    name = {0: 'first', 1: 'repeated', None: 'pooled'}[h]
    print(f'  {name:8s} observed {v:+.6f} null mean {arr.mean():+.6f} one-sided p {(1 + (arr >= v).sum()) / (len(arr) + 1):.4f}')
