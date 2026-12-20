"""Paths, frame index and helpers shared by the scripts."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
ATFID = os.environ.get('ATFID_ROOT', os.path.join(DATA, 'atfid'))
CACHE = os.environ.get('CACHE_DIR', os.path.join(ROOT, 'cache'))
RUNS = os.environ.get('RUNS_DIR', os.path.join(ROOT, 'runs'))
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(ROOT, 'results'))

ROLES = {'node': 'energy_hr', 'fog': 'n_bag_hr', 'cloud': 'rgb_global'}
SEEDS = [0, 1, 2]
K = 10                          # fields of view per item in the reference protocol
AUTUMN = 'photo_autumn2025'     # the campaign with both classes in comparable numbers
N_BOOT = 500


def load_index():
    """Frame table. The row number is the frame id used in runs/ and results/.

    fib: 1 = polyester, 0 = polyamide or acrylic, NaN = other dominant fibre.
    order: position of the frame within its piece in the order of capture (video frames have no time stamp
    and are ordered by file name).
    """
    df = pd.read_csv(os.path.join(DATA, 'index.csv'))
    df['path'] = [os.path.join(ATFID, r) for r in df.rel]
    df['fib'] = np.where(df.fibre == 'PES', 1.0, np.where(df.fibre.isin(['PA', 'PAN']), 0.0, np.nan))
    key = df.ts.fillna('') + '|' + df.filename.astype(str)
    df['order'] = key.groupby(df.piece).rank(method='first').astype(int)
    return df


def load_pred(model, seed):
    """Out-of-fold scores written by train_cv.py (set: train / seen / new)."""
    return pd.read_csv(os.path.join(RUNS, model, 'pred_seed%d.csv' % seed))


def train_stats(p):
    """Mean and standard deviation of the fibre score over the training frames of each fold."""
    return p[p.set == 'train'].groupby('fold').o_fib.agg(['mean', 'std'])


def calibrate(nw, mode):
    """Calibrated log-odds of polyester for the frames of held-out articles.

    nw: frames with columns fold, campaign, fib and z (standardised score). The logistic map of a fold is
    fitted on the held-out frames of the other folds with balanced class weights, either for all campaigns
    ('global') or within the campaign of the frame ('session'); a campaign without at least ten frames of
    each class falls back to the global map.
    """
    lo = pd.Series(np.nan, index=nw.index)
    for f in sorted(nw.fold.unique()):
        te = nw.fold == f
        for c in nw.campaign.unique():
            tc = te & (nw.campaign == c) if mode == 'session' else te
            if tc.sum() == 0:
                continue
            tr = ~te & (nw.campaign == c) if mode == 'session' else ~te
            if mode == 'session' and (nw.loc[tr, 'fib'].nunique() < 2 or nw.loc[tr, 'fib'].value_counts().min() < 10):
                tr = ~te
            lr = LogisticRegression(C=1.0, class_weight='balanced').fit(nw.loc[tr, ['z']].values, nw.loc[tr, 'fib'].values)
            lo[tc] = lr.decision_function(nw.loc[tc, ['z']].values)
            if mode != 'session':
                break
    return lo


def bal_acc(y, yhat):
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return np.nan
    return 0.5 * ((yhat[y == 1] == 1).mean() + (yhat[y == 0] == 0).mean())


def boot_draws():
    """Article resamples shared by all 95% intervals (results/boot_articles.json), so that compared
    quantities are resampled identically."""
    path = os.path.join(RESULTS, 'boot_articles.json')
    if os.path.exists(path):
        return json.load(open(path, encoding='utf-8'))
    fr = pd.read_csv(os.path.join(RESULTS, 'e2_frames_calibrated.csv'), usecols=['specimen', 'campaign'])
    arts = {'all': sorted(fr.specimen.unique()), 'autumn': sorted(fr[fr.campaign == AUTUMN].specimen.unique())}
    out = {}
    for sc, seed in (('all', 2027), ('autumn', 2028)):
        rng = np.random.default_rng(seed)
        out[sc] = [rng.choice(arts[sc], len(arts[sc])).tolist() for _ in range(N_BOOT)]
    json.dump(out, open(path, 'w', encoding='utf-8'))
    return out


def resample_index(specimens, draw):
    """Row indices of a table for one resample of articles drawn with replacement."""
    pos = {}
    for i, s in enumerate(np.asarray(specimens)):
        pos.setdefault(s, []).append(i)
    return np.concatenate([pos[a] for a in draw if a in pos])


def save_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(obj, open(os.path.join(RESULTS, name), 'w', encoding='utf-8'), indent=1)
