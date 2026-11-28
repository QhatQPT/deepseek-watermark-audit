"""Replicate the frozen primary test, then run variants and official-only tests."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from stats_tests import (ALL_SPLITS, all_split_terms, frozen_p, frozen_signs, frozen_terms,
                         gloaguen_p, interaction_terms, rates_from_counts)

counts = np.load(sys.argv[1])  # route, opener, suffix, history, order, word
rates = rates_from_counts(counts)  # route, opener, suffix, history, word
delta = rates[0] - rates[1]
signs = frozen_signs()

print('== 1. Frozen primary test (first appearance), exact replication')
t = frozen_terms(delta[:, :, 0])
print(f'   effect {t.mean():.8f}  p {frozen_p(t, signs):.4f}')
t_rep = frozen_terms(delta[:, :, 1])
print(f'   repeated condition: effect {t_rep.mean():.8f}  p {frozen_p(t_rep, signs):.4f} (frozen analysis gave no p)')

big = np.random.default_rng(7).choice((-1., 1.), size=(199999, 48))
print('== 2. Robustness variants')
print(f'   first, 199,999 sign flips: p {frozen_p(t, big):.4f}')
two = np.abs(big @ t) >= abs(t.sum()) - 1e-12
print(f'   first, two-sided: p {(1 + two.sum()) / (len(big) + 1):.4f}')
ta = all_split_terms(delta[:, :, 0])
print(f'   first, averaged over all 35 opener splits: effect {ta.mean():.8f}  p {frozen_p(ta, big):.4f}')
pooled = rates_from_counts(counts.sum(axis=3))  # pool history
tp = frozen_terms(pooled[0] - pooled[1])
print(f'   both histories pooled: effect {tp.mean():.8f}  p {frozen_p(tp, big):.4f}')
for name, sl in (('owl-vs-fox only', [2, 3]),):
    tt = frozen_terms(delta[:, :, 0][..., sl])
    print(f'   first, {name}: p {frozen_p(tt, big):.4f}')
# per-split distribution of p
ps = [frozen_p(frozen_terms(delta[:, :, 0], s), big) for s in ALL_SPLITS]
print(f'   p across the 35 individual splits: min {min(ps):.4f}, median {np.median(ps):.4f}, max {max(ps):.4f}')

print('== 3. Per-route context dependence (does the suffix shift choices consistently across openers?)')
for ri, route in enumerate(('official', 'deepinfra')):
    for h in (0, 1):
        r = rates[ri, :, :, h]
        tr = frozen_terms(r)
        ti = interaction_terms(r)
        print(f'   {route:9s} history={h}: any suffix effect p {frozen_p(tr, big):.4f} (effect {tr.mean():.6f}); '
              f'non-additive part p {frozen_p(ti, big):.4f} (effect {ti.mean():.6f})')

print('== 4. Gloaguen Red-Green statistic, official only, first appearance')
rng = np.random.default_rng(11)
c = counts[0, :, :, 0].sum(axis=2)  # opener, suffix, word
n = c.sum(-1, keepdims=True)
phat = (c + 0.5) / (n + 2)
for wi, w in enumerate(('cat', 'dog', 'fox', 'owl')):
    if w in ('fox', 'owl'):
        L = np.log(phat[..., wi] / (1 - phat[..., wi]))
        p, S = gloaguen_p(L, rng)
        cd = counts[1, :, :, 0].sum(axis=2)
        phd = (cd + 0.5) / (cd.sum(-1, keepdims=True) + 2)
        Ld = np.log(phd[..., wi] / (1 - phd[..., wi]))
        pd, Sd = gloaguen_p(Ld, rng)
        print(f'   x={w}: official S={S} p {p:.4f} | deepinfra S={Sd} p {pd:.4f}')
