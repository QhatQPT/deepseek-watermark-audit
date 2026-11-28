"""Route-label permutation null for the real data, and the weakest SynthID mix the primary test catches."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from stats_tests import (EVEN, ODD, additive_residual, draw, frozen_p, frozen_signs, frozen_terms,
                         rates_from_counts, tournament)

counts = np.load(sys.argv[1])  # route, opener, suffix, history, order, word
PERMS = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
rng = np.random.default_rng(99)


def inter_terms(delta):
    f = [additive_residual(delta[ix].mean(axis=0)) for ix in (EVEN, ODD)]
    return (f[0] * f[1]).sum(-1)


def statistics(c):
    r = rates_from_counts(c)
    out = {}
    d0 = r[0, :, :, 0] - r[1, :, :, 0]
    d1 = r[0, :, :, 1] - r[1, :, :, 1]
    rp = rates_from_counts(c.sum(axis=3))
    dp = rp[0] - rp[1]
    out['frozen_first'] = frozen_terms(d0).sum()
    out['frozen_repeated'] = frozen_terms(d1).sum()
    out['frozen_pooled'] = frozen_terms(dp).sum()
    out['inter_first'] = inter_terms(d0).sum()
    out['inter_repeated'] = inter_terms(d1).sum()
    out['inter_pooled'] = inter_terms(dp).sum()
    # cross-history consistency of the route difference (same 4-token context in both histories)
    a = additive_residual(d0.mean(axis=0))
    b = additive_residual(d1.mean(axis=0))
    out['cross_history'] = (a * b).sum()
    return out


obs = statistics(counts)

# Expand to individual responses: cell index, route, word
shape = counts.shape[1:5]  # opener, suffix, history, order
ncell = int(np.prod(shape))
cell_ids, routes, words = [], [], []
flat = counts.reshape(2, ncell, 4)
for r in range(2):
    for w in range(4):
        k = flat[r, :, w]
        cell_ids.append(np.repeat(np.arange(ncell), k))
        routes.append(np.full(k.sum(), r))
        words.append(np.full(k.sum(), w))
cell_ids = np.concatenate(cell_ids)
routes = np.concatenate(routes)
words = np.concatenate(words)
n_off = flat[0].sum(-1)
order0 = np.argsort(cell_ids, kind='stable')
cell_sorted = cell_ids[order0]
start = np.searchsorted(cell_sorted, np.arange(ncell))
N = len(cell_ids)
print(f'responses {N}, cells {ncell}')

null = {k: [] for k in obs}
for i in range(PERMS):
    key = rng.random(N)
    o = np.lexsort((key, cell_ids))
    pos = np.arange(N) - start[cell_ids[o]]
    new_route = (pos >= n_off[cell_ids[o]]).astype(int)  # first n_off of each cell -> official
    idx = (new_route * ncell + cell_ids[o]) * 4 + words[o]
    c = np.bincount(idx, minlength=2 * ncell * 4).reshape(2, *shape, 4)
    for k, v in statistics(c).items():
        null[k].append(v)
print(f'Route-label permutation test ({PERMS} shuffles within each prompt cell):')
for k, v in obs.items():
    arr = np.array(null[k])
    p = (1 + np.sum(arr >= v - 1e-15)) / (len(arr) + 1)
    print(f'  {k:16s} observed {v:+.6f}  null mean {arr.mean():+.6f}  one-sided p {p:.4f}')
