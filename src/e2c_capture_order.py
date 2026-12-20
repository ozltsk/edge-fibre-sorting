"""E2c. Stopping rule and fixed protocol with the fields of view in the order of capture (node, session
calibration). Output: results/e2c_capture.csv.

Usage: python e2c_capture_order.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUTUMN, K, RESULTS, bal_acc  # noqa: E402


def rule(v, th):
    v = v[~np.isnan(v)]
    cm = np.cumsum(v) / np.arange(1, len(v) + 1)
    st = np.where((np.arange(1, len(v) + 1) >= 2) & (np.abs(cm) >= th))[0]
    k = st[0] if len(st) else len(v) - 1
    return k + 1, int(cm[k] > 0)


fr = pd.read_csv(os.path.join(RESULTS, 'e2_frames_calibrated.csv'))
fr = fr[(fr['mode'] == 'session') & (fr.role == 'node') & (fr.order <= K)]
rows = []
for seed, g in fr.groupby('seed'):
    pcs = g.groupby('piece').agg(fib=('fib', 'first'), camp=('campaign', 'first'))
    L = np.full((len(pcs), K), np.nan)
    pos = {p: i for i, p in enumerate(pcs.index)}
    for r in g.itertuples():
        L[pos[r.piece], r.order - 1] = r.lo
    y = pcs.fib.values.astype(int)
    scopes = {'all': np.ones(len(y), bool), 'autumn': pcs.camp.values == AUTUMN}
    for th in (0.5, 0.75, 1.0, 1.5, 2.0):
        res = [rule(L[i], th) for i in range(len(y))]
        f = np.array([a for a, _ in res])
        d = np.array([b for _, b in res])
        for sc, m in scopes.items():
            rows.append(dict(seed=seed, order='capture', th=th, scope=sc, frames=f[m].mean(), ba=bal_acc(y[m], d[m])))
    for k in range(1, K + 1):
        s = np.nanmean(L[:, :k], 1)
        for sc, m in scopes.items():
            rows.append(dict(seed=seed, order='capture_fixed', th=k, scope=sc, frames=k, ba=bal_acc(y[m], (s[m] > 0).astype(int))))
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, 'e2c_capture.csv'), index=False)
