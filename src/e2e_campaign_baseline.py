"""E2e. Campaign-only baseline in the same folds.

Every test item gets the share of polyester among the training items of its campaign (the other folds of the
same seed) and is called polyester if this share exceeds the overall training share. Outputs:
results/e2e_campaign_items.csv and e2e.json with the AUC obtained when the shares are computed on all items,
test items included (for comparison only; this leaks the test labels).

Usage: python e2e_campaign_baseline.py
"""
import os
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import K, RESULTS, save_json  # noqa: E402

fr = pd.read_csv(os.path.join(RESULTS, 'e2_frames_calibrated.csv'))
fr = fr[fr.order <= K]
base = fr[(fr.role == 'node') & (fr['mode'] == 'global')]
its = base.groupby(['seed', 'piece']).agg(fold=('fold', 'first'), fib=('fib', 'first'), specimen=('specimen', 'first'),
                                          camp=('campaign', 'first')).reset_index()
rows = []
for (seed, f), te in its.groupby(['seed', 'fold']):
    tr = its[(its.seed == seed) & (its.fold != f)]
    share = tr.groupby('camp').fib.mean()
    overall = tr.fib.mean()
    for r in te.itertuples():
        s = share.get(r.camp, overall)
        rows.append(dict(seed=seed, piece=r.piece, specimen=r.specimen, camp=r.camp, fib=r.fib, s=s, dec=int(s > overall)))
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, 'e2e_campaign_items.csv'), index=False)
pcs = its[its.seed == its.seed.min()]
save_json({'full_data_auc': float(roc_auc_score(pcs.fib, pcs.groupby('camp').fib.transform('mean')))}, 'e2e.json')
