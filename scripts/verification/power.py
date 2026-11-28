"""Power of the tests when the base choice distribution is DeepSeek's real one (not SmolLM2's)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from stats_tests import (draw, frozen_p, frozen_signs, frozen_terms, gloaguen_p, interaction_terms,
                         kgw, rates_from_counts, tournament)

counts = np.load(sys.argv[1])
KEYS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
G_KEYS = int(sys.argv[3]) if len(sys.argv) > 3 else 60
rng = np.random.default_rng(20261128)
signs = frozen_signs()

first = counts[:, :, :, 0]  # route, opener, suffix, order, word
n_real = first.sum(-1)  # route, opener, suffix, order
pooled = first.sum(axis=(0, 1)).astype(float) + 0.25  # suffix, order, word
base_so = pooled / pooled.sum(-1, keepdims=True)
base = np.broadcast_to(base_so, (8, 48, 4, 4))
flat = np.full_like(base, 0.25)


def interaction_delta_terms(delta):
    from stats_tests import additive_residual, EVEN, ODD
    f = [additive_residual(delta[ix].mean(axis=0)) for ix in (EVEN, ODD)]
    return (f[0] * f[1]).sum(-1)


def watermark(kind, b):
    if kind == 'off':
        return b
    if kind.startswith('synthid'):
        depth = int(kind.split('_d')[1].split('_')[0])
        if 'percell' in kind:  # longer n-gram: context differs per opener
            g = rng.integers(0, 2, size=(8, 48, 1, 4, depth))
        else:
            g = rng.integers(0, 2, size=(1, 48, 1, 4, depth))
        g = np.broadcast_to(g, b.shape + (depth,))
        m = tournament(b, g)
        if 'quarter' in kind:
            m = 0.75 * b + 0.25 * m
        return m
    if kind.startswith('kgw'):
        d = float(kind.split('_')[1])
        green = np.broadcast_to(rng.integers(0, 2, size=(1, 48, 1, 4)), b.shape)
        return kgw(b, green, d)
    raise ValueError(kind)


def simulate(kind, b, keys):
    det = {'frozen': 0, 'interaction2route': 0, 'official_interaction': 0}
    for _ in range(keys):
        p_off = watermark(kind, b)
        c_off = draw(rng, n_real[0], p_off)
        c_ctl = draw(rng, n_real[1], b)
        r_off, r_ctl = rates_from_counts(c_off), rates_from_counts(c_ctl)
        d = r_off - r_ctl
        det['frozen'] += frozen_p(frozen_terms(d), signs) <= 0.01
        det['interaction2route'] += frozen_p(interaction_delta_terms(d), signs) <= 0.01
        det['official_interaction'] += frozen_p(interaction_terms(r_off), signs) <= 0.01
    return {k: v / keys for k, v in det.items()}


def simulate_gloaguen(kind, b, keys):
    hits = 0
    grng = np.random.default_rng(5)
    for _ in range(keys):
        c = draw(rng, n_real[0], watermark(kind, b)).sum(axis=2)  # opener, suffix, word
        ph = (c + 0.5) / (c.sum(-1, keepdims=True) + 2)
        L = np.log(ph[..., 3] / (1 - ph[..., 3]))
        p, _ = gloaguen_p(L, grng, perms=2000)
        hits += p <= 0.01
    return hits / keys


kinds = ['off', 'synthid_d30', 'synthid_d8', 'synthid_d30_quarter', 'synthid_d8_quarter',
         'synthid_d2', 'synthid_d8_percell', 'synthid_d30_percell', 'kgw_2', 'kgw_1', 'kgw_0.5']
print(f'DeepSeek base: real first-appearance distributions; {KEYS} random keys per row; alpha 0.01')
for kind in kinds:
    res = simulate(kind, base, KEYS)
    print(f'  {kind:22s} ' + '  '.join(f'{k} {v:.3f}' for k, v in res.items()), flush=True)
print('Reference: flat 25% base (high entropy)')
for kind in ['off', 'synthid_d8', 'synthid_d8_quarter']:
    res = simulate(kind, flat, KEYS)
    print(f'  {kind:22s} ' + '  '.join(f'{k} {v:.3f}' for k, v in res.items()), flush=True)
# Real-data value of the two-route interaction-only test
real = rates_from_counts(counts)
for h, name in ((0, 'first'), (1, 'repeated')):
    d = real[0, :, :, h] - real[1, :, :, h]
    print(f'REAL two-route interaction-only test, {name}: p {frozen_p(interaction_delta_terms(d), signs):.4f}')
pooled_r = rates_from_counts(counts.sum(axis=3))
print(f'REAL two-route interaction-only test, histories pooled: p {frozen_p(interaction_delta_terms(pooled_r[0]-pooled_r[1]), signs):.4f}')

# Heterogeneous base: per (opener, suffix, order) pooled over routes, shrunk 50/50 toward suffix-order mean
cell = first.sum(axis=0).astype(float)  # opener, suffix, order, word
cell_p = (cell + 16 * base_so[None]) / (cell.sum(-1, keepdims=True) + 16)
print('Heterogeneous base (opener-specific), weaker configurations')
for kind in ['off', 'synthid_d8_quarter', 'synthid_d1', 'synthid_d1_quarter', 'kgw_0.25', 'kgw_0.1']:
    res = simulate(kind, cell_p, KEYS)
    print(f'  {kind:22s} ' + '  '.join(f'{k} {v:.3f}' for k, v in res.items()), flush=True)

# how much does a depth-8 / depth-30 tournament move DeepSeek's owl share at a fixed context?
shifts = {}
for depth in (8, 30):
    g = rng.integers(0, 2, size=(2000, 4, depth))
    b0 = np.broadcast_to(base_so.mean(axis=(0, 1)), (2000, 4)).copy()
    m = tournament(b0.copy(), g)
    shifts[depth] = np.abs(m - b0).sum(-1) / 2
print('average base distribution over suffixes:', np.round(base_so.mean(axis=(0, 1)), 3))
for depth, s in shifts.items():
    print(f'  depth {depth}: total-variation shift at a fixed context, median {np.median(s):.3f}, '
          f'10th pct {np.quantile(s, .1):.3f}, 90th pct {np.quantile(s, .9):.3f}')
