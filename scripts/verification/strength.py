"""What watermark strength would the observed route differences correspond to?"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from stats_tests import draw, frozen_p, frozen_signs, frozen_terms, rates_from_counts, tournament

counts = np.load(sys.argv[1])  # route, opener, suffix, history, order, word
KEYS = int(sys.argv[2])
rng = np.random.default_rng(4242)
signs = frozen_signs()
n_real = counts.sum(-1)  # route, opener, suffix, history, order

# heterogeneous base per (opener, suffix, history, order), pooled over routes, shrunk toward suffix mean
pooled_cell = counts.sum(axis=0).astype(float)
suffix_mean = pooled_cell.sum(axis=0, keepdims=True) + 0.25
suffix_mean /= suffix_mean.sum(-1, keepdims=True)
base = (pooled_cell + 16 * suffix_mean) / (pooled_cell.sum(-1, keepdims=True) + 16)

OBS = {'first': 0.017401, 'repeated': 0.097136, 'pooled': 0.058685}
print('observed frozen statistics (sum over suffixes):', OBS)
for depth in (30, 8):
    for lam in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.25):
        stats = {'first': [], 'repeated': [], 'pooled': []}
        det = 0
        for _ in range(KEYS):
            g = rng.integers(0, 2, size=(1, 48, 1, 1, 4, depth))
            g = np.broadcast_to(g, base.shape + (depth,))
            marked = (1 - lam) * base + lam * tournament(base, g) if lam else base
            c = np.stack([draw(rng, n_real[0], marked), draw(rng, n_real[1], base)])
            r = rates_from_counts(c)
            t1 = frozen_terms(r[0, :, :, 0] - r[1, :, :, 0])
            stats['first'].append(t1.sum())
            stats['repeated'].append(frozen_terms(r[0, :, :, 1] - r[1, :, :, 1]).sum())
            rp = rates_from_counts(c.sum(axis=3))
            stats['pooled'].append(frozen_terms(rp[0] - rp[1]).sum())
            det += frozen_p(t1, signs) <= 0.01
        s = {k: np.array(v) for k, v in stats.items()}
        below = (s['first'] <= OBS['first']).mean()
        print(f'depth {depth:2d} mix {lam:5.3f}: primary-test detection {det / KEYS:.3f}; median stat '
              f"first {np.median(s['first']):.4f}, repeated {np.median(s['repeated']):.4f}, "
              f"pooled {np.median(s['pooled']):.4f}; P(first stat <= observed) {below:.3f}", flush=True)
