"""Could the 12-suffix run have seen a ~10% SynthID-like mix? And is the 48-suffix signal spread out?"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from stats_tests import frozen_p, frozen_signs, frozen_terms, rates_from_counts, tournament

# ---- part A: concentration of the 48-suffix pooled signal
counts = np.load(sys.argv[1])
rp = rates_from_counts(counts.sum(axis=3))
terms = frozen_terms(rp[0] - rp[1])
order = np.argsort(terms)[::-1]
share = np.cumsum(terms[order]) / terms.sum()
print('48-suffix pooled signal: total', round(terms.sum(), 4), '; top-5 suffix share', np.round(share[4], 2),
      '; positive terms', int((terms > 0).sum()), 'of 48')
signs = frozen_signs()
loo = [frozen_p(np.delete(terms, i), signs[:, :47]) for i in range(48)]
print(f'  leave-one-suffix-out p (sign-flip): max {max(loo):.4f}, median {np.median(loo):.4f}')
r = rates_from_counts(counts)
for h in (0, 1):
    d = (r[0, :, :, h] - r[1, :, :, h]).mean(axis=0)  # suffix, word
    print(f'  history {h}: mean |official - deepinfra| per suffix & word {np.abs(d).mean():.4f}; '
          f'owl share official {r[0, :, :, h, 3].mean():.3f} vs deepinfra {r[1, :, :, h, 3].mean():.3f}')

# ---- part B: power of the 12-suffix run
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
rng = np.random.default_rng(77)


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
        u0 = rng.random(pb.shape[:-1])[..., None] < np.cumsum(mk, -1)
        u1 = rng.random(pb.shape[:-1])[..., None] < np.cumsum(pb, -1)
        w0 = u0.argmax(-1)
        w1 = u1.argmax(-1)
        cc[0] = np.eye(4, dtype=int)[w0] * paired[..., None]
        cc[1] = np.eye(4, dtype=int)[w1] * paired[..., None]
        out.append(stat(cc))
    return np.array(out)


null = simulate(0, 30, 600)
thr = np.quantile(null, 0.99)
print(f'12-suffix run: observed pooled stat {stat(c * paired[None, ..., None]):+.5f}; null 99th pct {thr:.5f}')
for depth in (30, 8):
    for lam in (0.05, 0.1, 0.25):
        s = simulate(lam, depth, 300)
        print(f'  depth {depth} mix {lam:.2f}: detection at alpha 0.01 {(s > thr).mean():.3f}; median stat {np.median(s):.5f}')
