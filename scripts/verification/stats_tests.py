"""Shared statistics: frozen primary test, variants, official-only tests, SynthID/KGW simulators."""
from itertools import combinations

import numpy as np

SEED = 2026112848
EVEN, ODD = [0, 2, 4, 6], [1, 3, 5, 7]


def rates_from_counts(c):
    """c: (..., order, word) counts -> rates averaged over orders (..., word)."""
    n = c.sum(-1, keepdims=True)
    return (c / n).mean(axis=-2)


def frozen_terms(delta, folds=(EVEN, ODD)):
    f = [delta[list(ix)].mean(axis=0) for ix in folds]
    f = [x - x.mean(axis=0) for x in f]
    return (f[0] * f[1]).sum(axis=-1)  # per suffix


def frozen_p(terms, signs):
    obs = terms.sum()
    return (1 + np.count_nonzero(signs @ terms >= obs - 1e-12)) / (len(signs) + 1)


def frozen_signs(n_suffix=48):
    return np.random.default_rng(SEED + 1).choice((-1., 1.), size=(9999, n_suffix))


ALL_SPLITS = [(list(a), [i for i in range(8) if i not in a]) for a in combinations(range(8), 4) if 0 in a]


def all_split_terms(delta):
    """Average the cross-fold product over all 35 balanced opener splits."""
    return np.mean([frozen_terms(delta, s) for s in ALL_SPLITS], axis=0)


def additive_residual(x):
    """x: (48, word) over the 4x3x2x2 factorial suffix design; remove grand mean + main effects."""
    y = x.reshape(4, 3, 2, 2, -1)
    g = y.mean(axis=(0, 1, 2, 3), keepdims=True)
    r = y - g
    for ax in range(4):
        other = tuple(i for i in range(4) if i != ax)
        r = r - (y.mean(axis=other, keepdims=True) - g)
    return r.reshape(48, -1)


def interaction_terms(rates_route):
    """rates_route: (opener, suffix, word). Cross-fold product of non-additive residuals."""
    f = [additive_residual(rates_route[ix].mean(axis=0)) for ix in (EVEN, ODD)]
    return (f[0] * f[1]).sum(axis=-1)


def tournament(p, g):
    """SynthID non-distortionary update (HF update_scores): p (...,V), g (...,V,depth) in {0,1}."""
    p = p.copy()
    for i in range(g.shape[-1]):
        gi = g[..., i]
        mass = (gi * p).sum(-1, keepdims=True)
        p = np.clip(p * (1 + gi - mass), 0, None)
    return p / p.sum(-1, keepdims=True)


def kgw(p, green, delta):
    logit = np.log(np.clip(p, 1e-12, None)) + delta * green
    e = np.exp(logit - logit.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def draw(rng, n, p):
    """n: int array (...), p: (..., V). Multinomial counts."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0, None)
    p = p / p.sum(-1, keepdims=True)
    p[..., :-1] *= 1 - 1e-12
    return rng.multinomial(n, p)


def gloaguen_S(L, r=1.96):
    """Red-Green statistic of Gloaguen et al. (ICLR 2025) on a logit matrix L[t1, t2]."""
    sigma = np.sqrt(np.median(L.var(axis=-1), axis=-1))[..., None, None]
    med = np.median(L, axis=-1, keepdims=True)  # median conditioned on t1
    R = (L - med) < -r * sigma
    G = (L - med) > r * sigma
    cnt = np.maximum(R.sum(axis=-2), G.sum(axis=-2))
    return cnt.max(-1) - cnt.min(-1)


def gloaguen_p(L, rng, perms=10000, chunk=2000):
    obs = gloaguen_S(L)
    flat = L.reshape(-1)
    hits = 0
    done = 0
    while done < perms:
        k = min(chunk, perms - done)
        idx = np.argsort(rng.random((k, flat.size)), axis=1)
        Lp = flat[idx].reshape(k, *L.shape)
        hits += int((gloaguen_S(Lp) >= obs).sum())
        done += k
    return hits / perms, int(obs)
