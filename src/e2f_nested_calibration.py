"""E2f. Strictly nested calibration.

In E2 the map of a test fold is fitted on the out-of-fold scores of the other folds; these scores come from
models trained with the test articles. Here the map of each fold is fitted only on the frames that its own
model did not use in training (set 'seen': the last 30% of the frames of every piece of its training articles)
and is applied to the same model, so that neither the model nor the calibration frames depend on the test fold.
Output: results/e2f.json (item-level AUC and Balanced Accuracy, ten frames, mean of three seeds).

Usage: python e2f_nested_calibration.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUTUMN, K, ROLES, SEEDS, bal_acc, load_index, load_pred, save_json, train_stats  # noqa: E402

df = load_index()


def nested(role, seed, mode):
    p = load_pred(ROLES[role], seed)
    st = train_stats(p)
    p['z'] = (p.o_fib - p.fold.map(st['mean'])) / p.fold.map(st['std'])
    p['fib'] = df.fib.values[p.frame.values]
    p['campaign'] = df.campaign.values[p.frame.values]
    p = p[p.fib.notna()]
    out = []
    for f, g in p.groupby('fold'):
        nw = g[g.set == 'new'].copy()
        sn = g[g.set == 'seen']
        nw['lo'] = np.nan
        for c in nw.campaign.unique():
            tc = nw.campaign == c
            tr = sn[sn.campaign == c] if mode == 'session' else sn
            if mode == 'session' and (tr.fib.nunique() < 2 or tr.fib.value_counts().min() < 10):
                tr = sn
            lr = LogisticRegression(C=1.0, class_weight='balanced').fit(tr[['z']].values, tr.fib.values)
            nw.loc[tc, 'lo'] = lr.decision_function(nw.loc[tc, ['z']].values)
        out.append(nw)
    nw = pd.concat(out)
    nw['piece'] = df.piece.values[nw.frame.values]
    nw['order'] = df.order.values[nw.frame.values]
    return nw[nw.order <= K]


res = {}
for mode in ('global', 'session'):
    for role in ROLES:
        its = []
        for s in SEEDS:
            it = nested(role, s, mode).groupby('piece').agg(s=('lo', 'mean'), fib=('fib', 'first'),
                                                             camp=('campaign', 'first')).reset_index()
            it['seed'] = s
            its.append(it)
        its = pd.concat(its)
        for sc in ('all', 'autumn'):
            x = its if sc == 'all' else its[its.camp == AUTUMN]
            res['%s|%s|%s' % (mode, role, sc)] = dict(
                auc=float(np.mean([roc_auc_score(q.fib, q.s) for _, q in x.groupby('seed')])),
                ba=float(np.mean([bal_acc(q.fib, q.s > 0) for _, q in x.groupby('seed')])))
save_json(res, 'e2f.json')
