"""Two zero-cost checks on the 48-suffix route difference.

If the official route carried a SynthID-style mix strong enough to reproduce the observed pooled
statistic, how often would
  (A) the pooled signal be as concentrated as observed (top-5 suffixes' share, positive-term count), and
  (B) the first-appearance statistic be as small as observed?
Base distributions and simulator follow strength.py (heterogeneous base, HF tournament update,
same g for one 4-token suffix context across openers, histories and option orders).
Usage: python -I pattern_check.py <verification_scripts_dir> <counts48.npy> [keys]
"""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np
from stats_tests import draw, frozen_terms, rates_from_counts, tournament

counts = np.load(sys.argv[2])  # route, opener, suffix, history, order, word
KEYS = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
rng = np.random.default_rng(20261128 + 7)
n_real = counts.sum(-1)

pooled_cell = counts.sum(axis=0).astype(float)
suffix_mean = pooled_cell.sum(axis=0, keepdims=True) + 0.25
suffix_mean /= suffix_mean.sum(-1, keepdims=True)
base = (pooled_cell + 16 * suffix_mean) / (pooled_cell.sum(-1, keepdims=True) + 16)


def summarize(c):
    r = rates_from_counts(c)
    first = frozen_terms(r[0, :, :, 0] - r[1, :, :, 0]).sum()
    rep = frozen_terms(r[0, :, :, 1] - r[1, :, :, 1]).sum()
    rp = rates_from_counts(c.sum(axis=3))
    t = frozen_terms(rp[0] - rp[1])
    pooled = t.sum()
    top5 = np.sort(t)[::-1][:5].sum() / pooled if pooled > 0 else np.nan
    return first, rep, pooled, top5, int((t > 0).sum())


obs = dict(zip(('first', 'repeated', 'pooled', 'top5', 'npos'), summarize(counts)))
print('observed:', {k: round(float(v), 4) for k, v in obs.items()})

LAMS = (0.0, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.25)
sims = {}
for depth in (30, 8):
    for lam in LAMS:
        out = []
        for _ in range(KEYS):
            g = np.broadcast_to(rng.integers(0, 2, size=(1, 48, 1, 1, 4, depth)), base.shape + (depth,))
            marked = (1 - lam) * base + lam * tournament(base, g) if lam else base
            c = np.stack([draw(rng, n_real[0], marked), draw(rng, n_real[1], base)])
            out.append(summarize(c))
        sims[(depth, lam)] = np.array(out, dtype=float)

print(f'\nper configuration ({KEYS} keys each)')
print('depth  mix    med_pooled  P(pooled>=obs)  med_top5  P(top5>=obs)  med_npos  P(first<=obs)')
for (depth, lam), a in sims.items():
    first, rep, pooled, top5, npos = a.T
    print(f'{depth:5d}  {lam:5.3f}  {np.median(pooled):10.4f}  {np.mean(pooled >= obs["pooled"]):14.3f}  '
          f'{np.nanmedian(top5):8.2f}  {np.nanmean(top5 >= obs["top5"]):12.3f}  {np.median(npos):8.1f}  '
          f'{np.mean(first <= obs["first"]):13.3f}')

# Condition on watermark strengths that reproduce the observed pooled statistic (uniform over grid > 0)
print('\nconditioned on pooled statistic within a factor of 1.25 of observed (watermark grid, mix > 0)')
for depth in (30, 8):
    a = np.concatenate([sims[(depth, lam)] for lam in LAMS if lam > 0])
    first, rep, pooled, top5, npos = a.T
    w = (pooled >= obs['pooled'] / 1.25) & (pooled <= obs['pooled'] * 1.25)
    lam_of = np.concatenate([np.full(KEYS, lam) for lam in LAMS if lam > 0])[w]
    A1 = top5[w] >= obs['top5']
    A2 = npos[w] <= obs['npos']
    B = first[w] <= obs['first']
    print(f'  depth {depth}: matched sims {w.sum()} (mix values: '
          + ', '.join(f'{l:g}:{(lam_of == l).sum()}' for l in sorted(set(lam_of))) + ')')
    print(f'    (A) top-5 share >= {obs["top5"]:.2f}: {A1.mean():.3f};  positive terms <= {obs["npos"]}: {A2.mean():.3f}')
    print(f'    (B) first-appearance stat <= {obs["first"]:.4f}: {B.mean():.3f};  '
          f'median first {np.median(first[w]):.4f}, median repeated {np.median(rep[w]):.4f}')
    print(f'    (A top-5) and (B) together: {(A1 & B).mean():.3f}')

# Null reference: no watermark, how often is the first-appearance stat this small, and pooled this large?
a0 = sims[(30, 0.0)]
print(f'\nno-watermark reference: P(first <= obs) {np.mean(a0[:, 0] <= obs["first"]):.3f}; '
      f'P(pooled >= obs) {np.mean(a0[:, 2] >= obs["pooled"]):.4f}')
