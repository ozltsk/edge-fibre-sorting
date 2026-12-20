"""E2. Sequential acquisition on the node, stopping rule and referral of undecided items to the fog.

Input: out-of-fold frame scores of the three models (runs/). The item is a piece of fabric with ten fields of
view; scores are standardised with the training frames of the fold and calibrated (common.calibrate).
Outputs in results/: e2_fixed_k.csv (fixed number of frames), e2_sequential.csv (stopping rule on the node),
e2_cascade.csv (node with referral to the fog), e2_frames_calibrated.csv (calibrated frame log-odds).

Usage: python e2_sequential.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import K, RESULTS, ROLES, SEEDS, bal_acc, calibrate, load_index, load_pred, train_stats  # noqa: E402

RNG = np.random.default_rng(7)
N_PERM = 200
df = load_index()


def calibrated(role, seed, mode):
    p = load_pred(ROLES[role], seed)
    st = train_stats(p)
    p['z'] = (p.o_fib - p.fold.map(st['mean'])) / p.fold.map(st['std'])
    nw = p[p.set == 'new'].copy()
    nw['fib'] = df.fib.values[nw.frame.values]
    nw = nw[nw.fib.notna()].copy()
    nw['campaign'] = df.campaign.values[nw.frame.values]
    nw['lo'] = calibrate(nw, mode)
    for c in ('piece', 'specimen', 'order'):
        nw[c] = df[c].values[nw.frame.values]
    return nw[['frame', 'fold', 'piece', 'specimen', 'campaign', 'order', 'fib', 'z', 'lo']]


def item_matrix(nw):
    """Frame log-odds of each item in the order of capture: items x K (NaN if fewer frames)."""
    pieces = nw.drop_duplicates('piece').set_index('piece')[['specimen', 'campaign', 'fib']]
    L = np.full((len(pieces), K), np.nan)
    pos = {p: i for i, p in enumerate(pieces.index)}
    for r in nw.itertuples():
        if r.order <= K:
            L[pos[r.piece], r.order - 1] = r.lo
    return pieces, L


def run_rule(L, perm, th_stop, th_acc, kmin=2):
    """Stopping rule |mean log-odds| >= th_stop after at least kmin frames, for one order of the frames.
    Returns frames taken, decision (1 = polyester) and whether the item is accepted."""
    n = L.shape[0]
    frames = np.zeros(n, int)
    dec = np.zeros(n, int)
    acc = np.zeros(n, bool)
    for i in range(n):
        v = L[i, perm[i]]
        v = v[~np.isnan(v)]
        cm = np.cumsum(v) / np.arange(1, len(v) + 1)
        stop = np.where((np.arange(1, len(v) + 1) >= kmin) & (np.abs(cm) >= th_stop))[0]
        k = stop[0] if len(stop) else len(v) - 1
        frames[i] = k + 1
        dec[i] = int(cm[k] > 0)
        acc[i] = len(stop) > 0 or abs(cm[-1]) >= th_acc
    return frames, dec, acc


def perms(L):
    n = L.shape[0]
    return [np.tile(np.arange(K), (n, 1))] + [np.array([RNG.permutation(K) for _ in range(n)]) for _ in range(N_PERM)]


fixed_rows, seq_rows, casc_rows, item_rows = [], [], [], []
TH_STOP = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 99]
TH_ACC = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
TH_FOG = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
for mode, seed in [(m, s) for m in ('global', 'session') for s in SEEDS]:
    data = {r: calibrated(r, seed, mode) for r in ROLES}
    mats = {r: item_matrix(d) for r, d in data.items()}
    pieces = mats['node'][0]
    for r in ROLES:
        assert (mats[r][0].index == pieces.index).all()
    y = pieces.fib.values.astype(int)
    camp = pieces.campaign.values
    scopes = {'all': np.ones(len(y), bool), 'autumn': camp == 'photo_autumn2025'}
    P = perms(mats['node'][1])          # P[0]: order of capture, P[1:]: random orders
    # fixed protocol: the first k frames
    for r in ROLES:
        L = mats[r][1]
        for k in range(1, K + 1):
            for sc, m in scopes.items():
                aucs, bas = [], []
                for pm in P[:51]:
                    s = np.array([np.nanmean(L[i, pm[i][:k]]) for i in range(len(y))])
                    ok = m & ~np.isnan(s)
                    aucs.append(roc_auc_score(y[ok], s[ok]))
                    bas.append(bal_acc(y[ok], (s[ok] > 0).astype(int)))
                fixed_rows.append(dict(mode=mode, seed=seed, model=r, k=k, scope=sc, auc_capture=aucs[0], ba_capture=bas[0],
                                       auc_random=np.mean(aucs[1:]), ba_random=np.mean(bas[1:])))
    # stopping rule on the node alone: frames, coverage, quality of accepted items
    Ln, Lf = mats['node'][1], mats['fog'][1]
    for ts in TH_STOP:
        for ta in TH_ACC:
            res = [run_rule(Ln, pm, ts, ta) for pm in P]
            for sc, m in scopes.items():
                seq_rows.append(dict(mode=mode, seed=seed, th_stop=ts, th_acc=ta, scope=sc,
                                     frames=np.mean([x[0][m].mean() for x in res]),
                                     coverage=np.mean([x[2][m].mean() for x in res]),
                                     ba_accepted=np.nanmean([bal_acc(y[m & x[2]], x[1][m & x[2]]) for x in res]),
                                     ba_forced=np.nanmean([bal_acc(y[m], x[1][m]) for x in res])))
            # cascade: items undecided on the node are scored by the fog network on all K frames
            fog_s = np.nanmean(Lf, 1)
            for tf in TH_FOG:
                for sc, m in scopes.items():
                    cov_node, cov_tot, ba_tot, esc, fr = [], [], [], [], []
                    for fr_i, dec, acc in res:
                        e = ~acc
                        final = np.where(acc, dec, (fog_s > 0).astype(int))
                        decided = acc | (e & (np.abs(fog_s) >= tf))
                        cov_node.append(acc[m].mean())
                        esc.append(e[m].mean())
                        cov_tot.append(decided[m].mean())
                        ba_tot.append(bal_acc(y[m & decided], final[m & decided]))
                        fr.append(fr_i[m].mean())
                    casc_rows.append(dict(mode=mode, seed=seed, th_stop=ts, th_acc=ta, th_fog=tf, scope=sc, frames=np.mean(fr),
                                          node_coverage=np.mean(cov_node), escalated=np.mean(esc),
                                          coverage=np.mean(cov_tot), ba_accepted=np.nanmean(ba_tot)))
    for r in ROLES:
        d = data[r].copy()
        d['seed'], d['role'], d['mode'] = seed, r, mode
        item_rows.append(d)
    print(mode, 'seed', seed, 'items', len(y), 'polyester', y.sum(), 'autumn', scopes['autumn'].sum(), flush=True)

os.makedirs(RESULTS, exist_ok=True)
pd.DataFrame(fixed_rows).to_csv(os.path.join(RESULTS, 'e2_fixed_k.csv'), index=False)
pd.DataFrame(seq_rows).to_csv(os.path.join(RESULTS, 'e2_sequential.csv'), index=False)
pd.DataFrame(casc_rows).to_csv(os.path.join(RESULTS, 'e2_cascade.csv'), index=False)
pd.concat(item_rows).to_csv(os.path.join(RESULTS, 'e2_frames_calibrated.csv'), index=False)
