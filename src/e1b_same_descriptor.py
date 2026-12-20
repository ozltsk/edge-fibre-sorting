"""E1b. The same node descriptor (energy_hr) in the three placements.

Model, weights, calibration and decision rule are the same; only the input received by the place of computation
changes:
  orig           - node: the frame as captured (colour is discarded by the input transform);
  png_grey       - fog: lossless grey central 768 x 768 crop (PNG);
  jpeg85_640_up  - cloud: frame reduced to 640 x 480 and JPEG 85; the server resizes it back to 1280 x 960
                   because the descriptor works at sensor resolution.
Every labelled frame is scored by the models of the three seeds (fold in which its article was held out); then
calibration and item decisions as in E2. Also measured: server-side decoding time (one thread, the same 30
frames as in E3). Needs the images and the trained weights.
Outputs: results/e1b_same_descriptor.csv (frame scores), e1b_items.csv, e1b.json.

Usage: python e1b_same_descriptor.py [--reuse]   (--reuse: take the frame scores from the existing csv)
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep  # noqa: E402
from common import AUTUMN, K, RESULTS, RUNS, SEEDS, bal_acc, calibrate, load_index, load_pred, save_json, train_stats  # noqa: E402
from models import make_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--reuse', action='store_true')
args = ap.parse_args()
torch.set_num_threads(4)
EV = 384
CONDS = ['orig', 'png_grey', 'jpeg85_640_up']

df = load_index()
pred = {s: load_pred('energy_hr', s) for s in SEEDS}
new = {s: p[p.set == 'new'].set_index('frame') for s, p in pred.items()}
sel = np.array(sorted(set(new[0].index) & set(df.index[df.fib.notna()])))
models = {}


def model(s, f):
    if (s, f) not in models:
        m = make_model('energy_hr')
        m.load_state_dict(torch.load(os.path.join(RUNS, 'energy_hr', 'seed%d_fold%d.pt' % (s, f)), map_location='cpu'))
        models[s, f] = m.eval()
    return models[s, f]


def n_input(rgb_native):
    c = prep.q8(prep.native_input(rgb_native)).astype(np.float32) / prep.Q
    a = (prep.NAT - EV) // 2
    return torch.from_numpy(np.ascontiguousarray(c[a:a + EV, a:a + EV]))[None]


def conditions(rgb):
    out = {'orig': (rgb, None)}
    grey = np.round(rgb.astype(np.float32).mean(2)).astype(np.uint8)
    c = grey[(960 - prep.NAT) // 2:(960 + prep.NAT) // 2, (1280 - prep.NAT) // 2:(1280 + prep.NAT) // 2]
    out['png_grey'] = (np.repeat(grey[..., None], 3, 2), len(cv2.imencode('.png', c, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1]))
    small = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
    ok, b = cv2.imencode('.jpg', cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    dec = cv2.cvtColor(cv2.imdecode(b, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    out['jpeg85_640_up'] = (cv2.resize(dec, (1280, 960), interpolation=cv2.INTER_CUBIC), len(b))
    return out


out_csv = os.path.join(RESULTS, 'e1b_same_descriptor.csv')
if args.reuse:
    res = pd.read_csv(out_csv)
else:
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for j, i in enumerate(sel):
            for name, (im, nb) in conditions(prep.load_native(df.path[i])).items():
                x = n_input(im)[None]
                row = dict(frame=int(i), cond=name, bytes=nb)
                for s in SEEDS:
                    row['s%d' % s] = float(model(s, int(new[s].fold[i]))(x)['out'][0, 1])
                rows.append(row)
            if j % 100 == 0:
                print(j, len(sel), '%.0fs' % (time.time() - t0), flush=True)
    res = pd.DataFrame(rows)
    os.makedirs(RESULTS, exist_ok=True)
    res.to_csv(out_csv, index=False)


def calibrated(cond, s, mode):
    st = train_stats(pred[s])
    sc = res[res.cond == cond].set_index('frame')['s%d' % s]
    nw = new[s].loc[sel].copy()
    nw['z'] = (sc.reindex(nw.index).values - nw.fold.map(st['mean'])) / nw.fold.map(st['std'])
    nw['fib'] = df.fib.values[nw.index]
    nw['campaign'] = df.campaign.values[nw.index]
    nw['lo'] = calibrate(nw, mode)
    for c in ('piece', 'specimen', 'order'):
        nw[c] = df[c].values[nw.index]
    return nw[nw.order <= K]


summ, tabs = {}, []
for mode in ('global', 'session'):
    for cond in CONDS:
        its = []
        for s in SEEDS:
            it = calibrated(cond, s, mode).groupby('piece').agg(s=('lo', 'mean'), fib=('fib', 'first'),
                                                                 specimen=('specimen', 'first'),
                                                                 camp=('campaign', 'first')).reset_index()
            it['seed'] = s
            its.append(it)
        its = pd.concat(its)
        tabs.append(its.assign(mode=mode, cond=cond))
        for sc in ('all', 'autumn'):
            x = its if sc == 'all' else its[its.camp == AUTUMN]
            summ['%s|%s|%s' % (mode, cond, sc)] = dict(
                auc=float(np.mean([roc_auc_score(q.fib, q.s) for _, q in x.groupby('seed')])),
                ba=float(np.mean([bal_acc(q.fib, q.s > 0) for _, q in x.groupby('seed')])))
pd.concat(tabs).to_csv(os.path.join(RESULTS, 'e1b_items.csv'), index=False)

# frame decisions changed relative to the node input (raw model output, threshold 0)
o = res[res.cond == 'orig'].set_index('frame')
summ['sd|orig'] = float(np.mean([o['s%d' % s].std() for s in SEEDS]))
for cond in CONDS[1:]:
    c = res[res.cond == cond].set_index('frame').reindex(o.index)
    summ['flips|' + cond] = float(np.mean([((o['s%d' % s] > 0) != (c['s%d' % s] > 0)).mean() for s in SEEDS]))
    summ['corr|' + cond] = float(np.mean([np.corrcoef(o['s%d' % s], c['s%d' % s])[0, 1] for s in SEEDS]))
    summ['maxdiff|' + cond] = float(max(np.abs(o['s%d' % s] - c['s%d' % s]).max() for s in SEEDS))
    summ['kB|' + cond] = float(res[res.cond == cond].bytes.mean() / 1024)

# server-side decoding time, one thread
cv2.setNumThreads(1)
photo = df[df.campaign.str.startswith('photo') & df.fib.notna()]
sample = photo.groupby('piece').head(1).sample(30, random_state=0)


def timeit(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1000


acc = {'jpeg640_decode_up': [], 'png_crop_decode': []}
for p in sample.path:
    rgb = prep.load_native(p)
    bj = cv2.imencode('.jpg', cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
    acc['jpeg640_decode_up'].append(timeit(lambda: cv2.resize(cv2.imdecode(bj, cv2.IMREAD_COLOR), (1280, 960),
                                                              interpolation=cv2.INTER_CUBIC)))
    grey = np.round(rgb.astype(np.float32).mean(2)).astype(np.uint8)[96:864, 256:1024]
    bp = cv2.imencode('.png', grey, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1]
    acc['png_crop_decode'].append(timeit(lambda: cv2.imdecode(bp, cv2.IMREAD_GRAYSCALE)))
for k, v in acc.items():
    summ['ms|' + k] = float(np.median(v))
save_json(summ, 'e1b.json')
