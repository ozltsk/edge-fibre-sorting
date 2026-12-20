"""E1. Effect of the uplink format (compression, reduced resolution) on the decisions of the trained models.

Every frame of a held-out article is re-encoded as a node would do before sending it to the fog or the cloud and
is scored by the model of the fold in which the article was held out. Conditions for the colour-free models
(energy_hr, n_bag_hr): orig (frame as captured), jpegQ (JPEG of quality Q at 1280 x 960), half (reduced to
640 x 480 and resized back). Conditions for the colour network: orig640 and jpegQ_640. The first five frames
of every piece with a time stamp are used. Needs the images and the trained weights in runs/.
Output: results/e1_uplink.csv (scores and encoded sizes).

Usage: python e1_uplink.py [--per_piece 5] [--limit N]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep  # noqa: E402
from common import RESULTS, RUNS, SEEDS, load_index, load_pred  # noqa: E402
from models import make_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--per_piece', type=int, default=5)
ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()
torch.set_num_threads(4)
EV = 384
QUALS = [95, 85, 75, 50]
MODELS = ['energy_hr', 'n_bag_hr', 'rgb_global']

df = load_index()
df['order_ts'] = df.groupby('piece').ts.rank(method='first')
sel = df[df.fib.notna() & (df.order_ts <= args.per_piece)].index.values
if args.limit:
    sel = sel[:args.limit]

fold_of, saved = {}, {}
for cfg in MODELS:
    for s in SEEDS:
        p = load_pred(cfg, s)
        p = p[p.set == 'new'].set_index('frame')
        fold_of[cfg, s], saved[cfg, s] = p.fold, p.o_fib
models = {}


def model(cfg, s, f):
    if (cfg, s, f) not in models:
        m = make_model(cfg)
        m.load_state_dict(torch.load(os.path.join(RUNS, cfg, 'seed%d_fold%d.pt' % (s, f)), map_location='cpu'))
        models[cfg, s, f] = m.eval()
    return models[cfg, s, f]


def n_input(rgb_native):
    """Colour-free input of the central EV x EV region, quantised as in the cache."""
    c = prep.q8(prep.native_input(rgb_native)).astype(np.float32) / prep.Q
    a = (prep.NAT - EV) // 2
    return torch.from_numpy(np.ascontiguousarray(c[a:a + EV, a:a + EV]))[None]


def rgb_input(rgb640):
    x = (torch.from_numpy(np.ascontiguousarray(rgb640)).permute(2, 0, 1).float() / 255 - 0.5) / 0.25
    return F.interpolate(x[None], size=(120, 160), mode='bilinear', antialias=True, align_corners=False)[0]


def jpeg(rgb, q):
    ok, b = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(b, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), len(b)


def png_gray(rgb):
    y = np.round(rgb.astype(np.float32).mean(2)).astype(np.uint8)
    return len(cv2.imencode('.png', y, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1])


out = os.path.join(RESULTS, 'e1_uplink.csv')
os.makedirs(RESULTS, exist_ok=True)
rows = []
t0 = time.time()
with torch.no_grad():
    for j, i in enumerate(sel):
        rgb = prep.load_native(df.path[i])
        small = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
        conds = {'orig': (rgb, rgb.size)}
        for q in QUALS:
            conds['jpeg%d' % q] = jpeg(rgb, q)
        conds['half'] = (cv2.resize(small, (1280, 960), interpolation=cv2.INTER_CUBIC), small.size)
        crop = rgb[(960 - prep.NAT) // 2:(960 + prep.NAT) // 2, (1280 - prep.NAT) // 2:(1280 + prep.NAT) // 2]
        meta = dict(frame=i, specimen=df.specimen[i], piece=df.piece[i], campaign=df.campaign[i], fib=df.fib[i],
                    png_gray_full=png_gray(rgb), png_gray_crop=png_gray(crop))
        for name, (im, nb) in conds.items():
            x = n_input(im)[None]
            row = dict(meta, cond=name, bytes=nb)
            for cfg in ('energy_hr', 'n_bag_hr'):
                for s in SEEDS:
                    row['%s_s%d' % (cfg, s)] = float(model(cfg, s, int(fold_of[cfg, s][i]))(x)['out'][0, 1])
            rows.append(row)
        for name, (im, nb) in [('orig640', (small, small.size))] + [('jpeg%d_640' % q, jpeg(small, q)) for q in QUALS]:
            x = rgb_input(im)[None]
            row = dict(meta, cond=name, bytes=nb)
            for s in SEEDS:
                row['rgb_global_s%d' % s] = float(model('rgb_global', s, int(fold_of['rgb_global', s][i]))(x)['out'][0, 1])
            rows.append(row)
        if j % 25 == 0:
            print(j, len(sel), '%.0fs' % (time.time() - t0), flush=True)
res = pd.DataFrame(rows)
res.to_csv(out, index=False)
# the 'orig' conditions must reproduce the stored out-of-fold scores
for cfg, cond in (('energy_hr', 'orig'), ('n_bag_hr', 'orig'), ('rgb_global', 'orig640')):
    o = res[res.cond == cond].set_index('frame')
    for s in SEEDS:
        a = o['%s_s%d' % (cfg, s)]
        print(cfg, s, 'max |score - stored score| %.4f' % np.abs(a - saved[cfg, s].reindex(a.index)).max())
