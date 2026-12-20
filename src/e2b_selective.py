"""E2b. Selective decisions: Balanced Accuracy of accepted items against coverage for each placement.

Item score = mean calibrated log-odds of its ten frames (results/e2_frames_calibrated.csv). Placements:
  node     - node only, the items with the largest |s_node| are decided;
  fog      - all frames go to the fog network;
  cloud    - all frames (640 x 480 JPEG) go to the colour network;
  sum      - node and fog scores are summed;
  cascade  - the node decides a fixed share q of items, the rest is referred to the fog network.
Outputs: results/e2b_selective.csv, e2b_cascade_front.csv (grid of node and fog thresholds), e2b_items.csv.

Usage: python e2b_selective.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUTUMN, K, RESULTS, bal_acc  # noqa: E402

fr = pd.read_csv(os.path.join(RESULTS, 'e2_frames_calibrated.csv'))
fr = fr[fr.order <= K]
COV = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def selective(s, y, cov):
    """Balanced Accuracy on the share cov of items with the largest |s|."""
    idx = np.argsort(-np.abs(s))[:int(round(cov * len(s)))]
    return bal_acc(y[idx], (s[idx] > 0).astype(int))


def cascade_front(sn, sf, y, grid_n, grid_f):
    pts = []
    for tn in grid_n:
        a = np.abs(sn) >= tn
        for tf in grid_f:
            d = a | (~a & (np.abs(sf) >= tf))
            if d.sum() < 4:
                continue
            dec = np.where(a, sn > 0, sf > 0).astype(int)
            pts.append((d.mean(), bal_acc(y[d], dec[d]), (~a).mean(), tn, tf))
    return pd.DataFrame(pts, columns=['coverage', 'ba', 'escalated', 'tn', 'tf'])


rows, fronts, items_all = [], [], []
for (mode, seed), g in fr.groupby(['mode', 'seed']):
    piv = g.pivot_table(index='piece', columns='role', values='lo', aggfunc='mean')
    meta = g.drop_duplicates('piece').set_index('piece').loc[piv.index, ['specimen', 'campaign', 'fib']]
    it = piv.join(meta)
    it['mode'], it['seed'] = mode, seed
    items_all.append(it.reset_index())
    for scope in ('all', 'autumn'):
        m = np.ones(len(it), bool) if scope == 'all' else (it.campaign == AUTUMN).values
        y = it.fib.values[m].astype(int)
        S = {'node': it.node.values[m], 'fog': it.fog.values[m], 'cloud': it.cloud.values[m],
             'sum': it.node.values[m] + it.fog.values[m]}
        for name, s in S.items():
            for c in COV:
                rows.append(dict(mode=mode, seed=seed, scope=scope, placement=name, coverage=c, ba=selective(s, y, c),
                                 uplinked=0.0 if name == 'node' else 1.0))
        grid = np.r_[0, np.quantile(np.abs(S['node']), np.linspace(0.05, 0.95, 19)), 99]
        gridf = np.r_[0, np.quantile(np.abs(S['fog']), np.linspace(0.05, 0.95, 19)), 99]
        fc = cascade_front(S['node'], S['fog'], y, grid, gridf)
        fc['mode'], fc['seed'], fc['scope'] = mode, seed, scope
        fronts.append(fc)
        # cascade with a preset share q of items decided on the node (no threshold is tuned on test items):
        # the q*N items with the largest |s_node| are accepted, the referred ones follow in decreasing |s_fog|
        N = len(y)
        for q in (0.3, 0.5, 0.7):
            nq = int(round(q * N))
            o = np.argsort(-np.abs(S['node']))
            acc_n, esc = o[:nq], o[nq:]
            esc = esc[np.argsort(-np.abs(S['fog'][esc]))]
            order = np.r_[acc_n, esc]
            dec = np.zeros(N, int)
            dec[acc_n] = (S['node'][acc_n] > 0).astype(int)
            dec[esc] = (S['fog'][esc] > 0).astype(int)
            for c in COV:
                n = int(round(c * N))
                idx = order[:n] if n > nq else o[:n]
                d = dec[idx] if n > nq else (S['node'][idx] > 0).astype(int)
                rows.append(dict(mode=mode, seed=seed, scope=scope, placement='cascade_q%02d' % int(q * 100),
                                 coverage=c, ba=bal_acc(y[idx], d), uplinked=1 - q))
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, 'e2b_selective.csv'), index=False)
pd.concat(fronts).to_csv(os.path.join(RESULTS, 'e2b_cascade_front.csv'), index=False)
pd.concat(items_all).to_csv(os.path.join(RESULTS, 'e2b_items.csv'), index=False)
