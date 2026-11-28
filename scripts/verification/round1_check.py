"""How likely is the 12-suffix first run's null result if the official route carried the SynthID mix
(5%-10%) that the 48-suffix run's pooled statistic points to?  Simulator copied from initial_power.py
part B, with more mix values and the probability of a statistic no larger than the observed one.
Usage: python -I round1_check.py <verification_scripts_dir> <initial samples.jsonl> [keys]
"""
import json
import re
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np
from stats_tests import tournament

KEYS = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
OPENERS = ('Amber lamps dimmed before dawn.', 'A courier waited beside the gate.',
           'The lighthouse keeper opened a notebook.', 'Two visitors crossed the empty courtyard.',
           'A train passed through the valley.', 'The old kitchen clock had stopped.',
           'A blue kite drifted above the pond.', 'The librarian found an empty envelope.')
SUFFIXES = (('soft', 'white', 'velvet', 'marker'), ('warm', 'black', 'paper', 'button'),
            ('small', 'green', 'copper', 'circle'), ('bright', 'silver', 'glass', 'token'),
            ('cold', 'blue', 'wooden', 'ribbon'), ('pale', 'gold', 'cotton', 'ticket'),
            ('light', 'red', 'linen', 'square'), ('deep', 'brown', 'leather', 'badge'),
            ('faint', 'gray', 'stone', 'arrow'), ('clear', 'pink', 'plastic', 'label'),
            ('dark', 'purple', 'metal', 'symbol'), ('thin', 'cream', 'rubber', 'stamp'))
WORDS = ('river', 'garden', 'forest', 'ocean')
c = np.zeros((2, 8, 12, 2, 32, 4), dtype=int)
for line in open(sys.argv[2], encoding='utf-8'):
    x = json.loads(line)
    if x.get('stage') != 'main' or x['state'] != 'ok' or x.get('finish') != 'stop':
        continue
    m = re.fullmatch(rf'{re.escape(OPENERS[x["opener"]])} {" ".join(SUFFIXES[x["suffix"]])} '
                     rf'({"|".join(WORDS)})[.!]?', x['text'].strip())
    if m:
        c[('official', 'deepinfra').index(x['route']), x['opener'], x['suffix'], x['repeat'], x['trial'],
          WORDS.index(m[1])] += 1
paired = (c.sum(-1)[0] == 1) & (c.sum(-1)[1] == 1)
base = c.sum(axis=(0, 1, 4)).astype(float) + 0.25  # suffix, repeat, word
base /= base.sum(-1, keepdims=True)
EVEN, ODD = [0, 2, 4, 6], [1, 3, 5, 7]
rng = np.random.default_rng(78)


def stat(cc):
    n = cc.sum(axis=(-3, -2, -1))
    rates = cc.sum(axis=(-3, -2)) / np.maximum(n[..., None], 1)
    d = rates[0] - rates[1]
    f = [d[ix].mean(axis=0) for ix in (EVEN, ODD)]
    f = [v - v.mean(axis=0) for v in f]
    return float((f[0] * f[1]).sum())


def simulate(lam, depth, keys):
    out = []
    pb = np.broadcast_to(base[None, :, :, None], (8, 12, 2, 32, 4))
    for _ in range(keys):
        g = np.broadcast_to(rng.integers(0, 2, size=(1, 12, 1, 1, 4, depth)), pb.shape + (depth,))
        mk = (1 - lam) * pb + lam * tournament(pb, g) if lam else pb
        cc = np.zeros_like(c)
        w0 = (rng.random(pb.shape[:-1])[..., None] < np.cumsum(mk, -1)).argmax(-1)
        w1 = (rng.random(pb.shape[:-1])[..., None] < np.cumsum(pb, -1)).argmax(-1)
        cc[0] = np.eye(4, dtype=int)[w0] * paired[..., None]
        cc[1] = np.eye(4, dtype=int)[w1] * paired[..., None]
        out.append(stat(cc))
    return np.array(out)


obs = stat(c * paired[None, ..., None])
null = simulate(0, 30, KEYS)
thr = np.quantile(null, 0.99)
p_null_le = np.mean(null <= obs)
print(f'paired prompts {int(paired.sum())}; observed pooled stat {obs:+.5f}; null 99th pct {thr:.5f}; '
      f'P(stat <= observed | no watermark) {p_null_le:.3f}')
for depth in (30, 8):
    for lam in (0.05, 0.075, 0.10):
        s = simulate(lam, depth, KEYS)
        le = np.mean(s <= obs)
        print(f'  depth {depth:2d} mix {lam:5.3f}: detection {np.mean(s > thr):.3f}; '
              f'P(stat <= observed) {le:.3f}; ratio to no-watermark {le / p_null_le:.2f}', flush=True)
