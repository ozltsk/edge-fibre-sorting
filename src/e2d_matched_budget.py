"""E2d. Stopping rule against a fixed number of frames at the same mean acquisition budget.

For every item the probability of a correct decision is averaged over the three seeds and over the orders of
the frames (order of capture; 200 random orders). A fixed protocol with a fractional budget F is a random mix of
floor(F) and ceil(F) frames, so its expected Balanced Accuracy is the linear interpolation between neighbouring
numbers of frames. The 95% interval of the difference (rule minus fixed protocol of the same budget) comes from
the shared article resamples.

Rules (kmin = smallest number of frames):
  mean   - |m_k| >= theta, m_k = mean calibrated log-odds (the rule of the paper), kmin = 2;
  mean3  - the same with kmin = 3;
  sum    - |S_k| >= theta, S_k = sum of log-odds (sequential probability ratio test), kmin = 2;
  tstat  - |m_k| / (s_k / sqrt(k)) >= theta, kmin = 3.

Outputs: results/e2d_budget.csv, e2d_frames_hist.csv, e2d_extra.json.

Usage: python e2d_matched_budget.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUTUMN, K, RESULTS, boot_draws, save_json  # noqa: E402

N_PERM = 200
RULES = {
    'mean': (2, [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]),
    'mean3': (3, [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]),
    'sum': (2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 14.0]),
    'tstat': (3, [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]),
}

fr = pd.read_csv(os.path.join(RESULTS, 'e2_frames_calibrated.csv'))
fr = fr[(fr['mode'] == 'session') & (fr.role == 'node') & (fr.order <= K)]
pcs = fr.groupby('piece').agg(fib=('fib', 'first'), camp=('campaign', 'first'), spec=('specimen', 'first'))
pos = {p: i for i, p in enumerate(pcs.index)}
n = len(pcs)
y = pcs.fib.values.astype(int)
seeds = sorted(fr.seed.unique())
L = np.full((len(seeds), n, K), np.nan)
for si, s in enumerate(seeds):
    for r in fr[fr.seed == s].itertuples():
        L[si, pos[r.piece], r.order - 1] = r.lo
assert not np.isnan(L).any()

rng = np.random.default_rng(7)
ORDERS = {'capture': np.tile(np.arange(K), (1, n, 1)),
          'random': np.stack([np.array([rng.permutation(K) for _ in range(n)]) for _ in range(N_PERM)])}


def stats(V, rule):
    """V: (..., K) frame log-odds in the order of acquisition. Returns the stopping statistic after each frame
    and the running mean m_k."""
    k = np.arange(1, K + 1)
    cs = np.cumsum(V, -1)
    m = cs / k
    if rule in ('mean', 'mean3'):
        return np.abs(m), m
    if rule == 'sum':
        return np.abs(cs), m
    ss = np.cumsum(V ** 2, -1)
    var = np.maximum(ss / k - m ** 2, 0) * k / np.maximum(k - 1, 1)
    return np.abs(m) / np.sqrt(var / k + 1e-6), m


def run(rule, th, order):
    """Probability of a correct decision, mean number of frames and distribution of the stopping frame per item."""
    kmin = RULES[rule][0]
    P = ORDERS[order]
    pc_, fr_ = np.zeros(n), np.zeros(n)
    hist = np.zeros((n, K))
    for si in range(len(seeds)):
        V = np.take_along_axis(np.broadcast_to(L[si], (len(P), n, K)), P, -1)
        st, m = stats(V, rule)
        ok = (st >= th) & (np.arange(1, K + 1) >= kmin)
        ok[..., -1] = True
        kk = ok.argmax(-1)
        mk = np.take_along_axis(m, kk[..., None], -1)[..., 0]
        pc_ += ((mk > 0).astype(int) == y).mean(0)
        fr_ += (kk + 1).mean(0)
        for j in range(K):
            hist[:, j] += (kk == j).mean(0)
    return pc_ / len(seeds), fr_ / len(seeds), hist / len(seeds)


def fixed(order):
    """Probability of a correct decision of every item with the first k = 1..K frames (n x K)."""
    P = ORDERS[order]
    out = np.zeros((n, K))
    for si in range(len(seeds)):
        V = np.take_along_axis(np.broadcast_to(L[si], (len(P), n, K)), P, -1)
        m = np.cumsum(V, -1) / np.arange(1, K + 1)
        out += ((m > 0).astype(int) == y[None, :, None]).mean(0)
    return out / len(seeds)


def ba(pc, idx):
    yy = y[idx]
    return 0.5 * (pc[idx][yy == 1].mean() + pc[idx][yy == 0].mean())


specs = pcs.spec.values
by_spec = {s: np.where(specs == s)[0] for s in np.unique(specs)}
SCOPES = {'all': np.arange(n), 'autumn': np.where(pcs.camp.values == AUTUMN)[0]}
DR = boot_draws()
BOOT = {sc: [np.concatenate([by_spec[s] for s in dr if s in by_spec]) for dr in DR[sc]] for sc in SCOPES}

rows, hrows = [], []
for order in ORDERS:
    FX = fixed(order)
    for sc, idx in SCOPES.items():
        fx_ba = np.array([ba(FX[:, k], idx) for k in range(K)])
        for k in range(K):
            rows.append(dict(order=order, scope=sc, rule='fixed', th=k + 1, frames=k + 1, ba=fx_ba[k], ba_fixed_eq=fx_ba[k],
                             diff=0.0, diff_lo=0.0, diff_hi=0.0))
    for rule, (kmin, ths) in RULES.items():
        for th in ths:
            pc_, f_, h_ = run(rule, th, order)
            for sc, idx in SCOPES.items():
                F = f_[idx].mean()
                b_rule = ba(pc_, idx)
                b_fix = np.interp(F, np.arange(1, K + 1), [ba(FX[:, k], idx) for k in range(K)])
                d = [ba(pc_, bi) - np.interp(f_[bi].mean(), np.arange(1, K + 1), [ba(FX[:, k], bi) for k in range(K)])
                     for bi in BOOT[sc]]
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append(dict(order=order, scope=sc, rule=rule, th=th, frames=F, ba=b_rule, ba_fixed_eq=b_fix,
                                 diff=b_rule - b_fix, diff_lo=lo, diff_hi=hi))
                if rule == 'mean':
                    hh = h_[idx].sum(0)
                    hrows.append(dict(order=order, scope=sc, th=th, **{'k%d' % (j + 1): hh[j] for j in range(K)}))
        print(order, rule, 'done', flush=True)

# allocation of the budget in the order of capture: mean frames per campaign and accuracy by stopping frame
extra = {}
camp = pcs.camp.values
for th in (0.5, 1.0):
    ks, cs = [], []
    for si in range(len(seeds)):
        st, m = stats(L[si], 'mean')
        ok = (st >= th) & (np.arange(1, K + 1) >= RULES['mean'][0])
        ok[:, -1] = True
        kk = ok.argmax(-1)
        ks.append(kk + 1)
        cs.append((np.take_along_axis(m, kk[:, None], -1)[:, 0] > 0).astype(int) == y)
    ks, cs = np.array(ks), np.array(cs)
    e = {'frames_' + c: float(ks[:, camp == c].mean()) for c in np.unique(camp)}
    for name, g in (('k2', ks == 2), ('k3_9', (ks > 2) & (ks < K)), ('k10', ks == K)):
        e['n_' + name] = float(g.sum() / len(seeds))
        e['acc_' + name] = float(cs[g].mean()) if g.any() else float('nan')
    extra['capture|%s' % th] = e

pd.DataFrame(rows).to_csv(os.path.join(RESULTS, 'e2d_budget.csv'), index=False)
pd.DataFrame(hrows).to_csv(os.path.join(RESULTS, 'e2d_frames_hist.csv'), index=False)
save_json(extra, 'e2d_extra.json')
