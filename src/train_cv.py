"""Article-disjoint cross-validation of one model.

For each fold the frames are split into three sets:
  train - the first 70% of the frames (by file name) of every piece of the training articles;
  seen  - the remaining frames of the same pieces, not used in training;
  new   - all frames of the held-out articles.
The model is trained on 'train' and scored on 'seen', 'new' and the first three frames of every training piece.
Writes runs/<model>/pred_seed<s>.csv (out-of-fold scores) and runs/<model>/seed<s>_fold<f>.pt.

Settings used in the paper (seeds 0, 1 and 2):
  python train_cv.py energy_hr --iters 400 --scale_aug 0.9,1.1 --camp_sampling --seed 0
  python train_cv.py n_bag_hr  --iters 600 --scale_aug 0.9,1.1 --camp_sampling --seed 0
  python train_cv.py rgb_global --iters 400 --seed 0
"""
import argparse
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep  # noqa: E402
from common import CACHE, RUNS, load_index  # noqa: E402
from models import HEADS, make_model  # noqa: E402

warnings.filterwarnings('ignore', message='The given NumPy array is not writable')   # read-only memory-mapped cache
CAMPS = ['photo_spring2025', 'photo_autumn2025', 'video_apr2025']
CROP = 48       # training window of the colour-free network
EV = 384        # side of the central region over which the frame output is averaged


class Data:
    def __init__(self, cfg):
        self.df = load_index()
        self.kind = 'rgb' if cfg == 'rgb_global' else 'n'
        if self.kind == 'rgb':
            self.rgb = np.load(os.path.join(CACHE, 'rgb.npy'), mmap_mode='r')        # N x 480 x 640 x 3 uint8
            self.H, self.W = self.rgb.shape[1:3]
        else:
            self.n = np.load(os.path.join(CACHE, 'n_native.npy'), mmap_mode='r')     # N x 768 x 768 int8
            self.H, self.W = self.n.shape[1:3]
        df = self.df
        df['camp'] = df.campaign.map({c: i for i, c in enumerate(CAMPS)})
        df['order'] = df.groupby('piece').filename.rank(method='first')

    def frame(self, i):
        if self.kind == 'rgb':
            return (torch.from_numpy(np.ascontiguousarray(self.rgb[i])).permute(2, 0, 1).float() / 255 - 0.5) / 0.25
        return torch.from_numpy(np.ascontiguousarray(self.n[i])).float()[None] / prep.Q

    def window(self, i, cy, cx, wh):
        return torch.from_numpy(np.ascontiguousarray(self.n[i, cy - wh:cy + wh, cx - wh:cx + wh])).float()[None] / prep.Q


def sample_bag(data, idxs, rng, crop, smin, smax):
    """Random crop x crop windows with arbitrary rotation, scale smin..smax and mirroring."""
    wh = int(math.ceil(crop * smax * 0.7072)) + 2
    wins, thetas = [], []
    for i in idxs:
        cy = int(rng.integers(wh, data.H - wh + 1))
        cx = int(rng.integers(wh, data.W - wh + 1))
        wins.append(data.window(i, cy, cx, wh))
        s = math.exp(rng.uniform(math.log(smin), math.log(smax))) * (crop / 2) / wh
        a = rng.uniform(0, 2 * math.pi)
        fl = 1.0 if rng.random() < 0.5 else -1.0
        thetas.append([[s * math.cos(a) * fl, -s * math.sin(a), 0.0], [s * math.sin(a) * fl, s * math.cos(a), 0.0]])
    x = torch.stack(wins)
    grid = F.affine_grid(torch.tensor(thetas, dtype=torch.float32), (len(idxs), x.shape[1], crop, crop), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)


def sample_global(data, idxs, rng):
    """Random crop of 60-100% of the frame area, resized to 160 x 120, flips, brightness and contrast."""
    out = []
    for i in idxs:
        a = rng.uniform(0.6, 1.0) ** 0.5
        h, w = int(prep.H * a), int(prep.W * a)
        y0, x0 = int(rng.integers(0, prep.H - h + 1)), int(rng.integers(0, prep.W - w + 1))
        t = torch.from_numpy(np.ascontiguousarray(data.rgb[i, y0:y0 + h, x0:x0 + w])).permute(2, 0, 1).float()[None]
        t = F.interpolate(t, size=(120, 160), mode='bilinear', antialias=True, align_corners=False)[0]
        t = (t / 255 - 0.5) / 0.25
        if rng.random() < 0.5:
            t = t.flip(2)
        if rng.random() < 0.5:
            t = t.flip(1)
        out.append(t * rng.uniform(0.8, 1.2) + rng.uniform(-0.3, 0.3))
    return torch.stack(out)


def full_input(data, cfg, i):
    x = data.frame(i)
    if cfg == 'rgb_global':
        return F.interpolate(x[None], size=(120, 160), mode='bilinear', antialias=True, align_corners=False)[0]
    y0, x0 = (x.shape[1] - EV) // 2, (x.shape[2] - EV) // 2
    return x[:, y0:y0 + EV, x0:x0 + EV]


def make_folds(df, k, seed):
    """Articles are assigned to k folds within strata of blend status and dominant fibre."""
    rng = np.random.default_rng(1000 + seed)
    art = df.drop_duplicates('specimen')[['specimen', 'blend', 'fibre']].copy()
    art['stratum'] = art.blend.astype(str) + '_' + art.fibre
    fold, cnt = {}, 0
    for st in sorted(art.stratum.unique()):
        names = art[art.stratum == st].specimen.tolist()
        rng.shuffle(names)
        for n in names:
            fold[n] = cnt % k
            cnt += 1
    return fold


def split_sets(df, fold, f):
    held = df.specimen.map(fold) == f
    n_piece = df.groupby('piece').order.transform('max')
    late = df.order > np.floor(n_piece * 0.7 + 1e-9)
    return np.where(held, 'new', np.where(late & (n_piece >= 2), 'seen', 'train'))


def train_fold(data, cfg, sets, args, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    df = data.df
    model = make_model(cfg)
    tr = np.where(sets == 'train')[0]
    arts = df.specimen.values[tr]
    by_art = {a: tr[arts == a] for a in np.unique(arts)}
    names = list(by_art)
    adf = df.iloc[tr].drop_duplicates('specimen').set_index('specimen')
    # articles are sampled uniformly or, with --camp_sampling, so that within each campaign both fibre classes
    # have equal weight and every campaign is weighted by the number of its polyester / non-polyester pairs
    aw = np.ones(len(names))
    if args.camp_sampling:
        a2 = adf.loc[names]
        for c in a2.campaign.unique():
            mc = (a2.campaign == c).values
            n1, n0 = int((a2.fib[mc] == 1).sum()), int((a2.fib[mc] == 0).sum())
            wc = min(n0, n1) + 0.5
            for yv, nv in ((1, n1), (0, n0)):
                if nv:
                    aw[mc & (a2.fib == yv).values] = wc / (2 * nv)
            aw[mc & a2.fib.isna().values] = wc / max(mc.sum(), 1) * 0.5
    aw = aw / aw.sum()
    pb = float((adf.loc[names].blend.values * aw).sum())
    fl = adf.loc[names].fib.values
    mfl = ~np.isnan(fl)
    pf = float((fl[mfl] * aw[mfl]).sum() / aw[mfl].sum())
    smin, smax = [float(v) for v in args.scale_aug.split(',')]
    crop = 160 if cfg.startswith('energy') else CROP
    mu = {'el': adf.el.mean(), 'gsm': adf.gsm.mean()}
    sd = {'el': adf.el.std() + 1e-6, 'gsm': adf.gsm.std() + 1e-6}
    Y = torch.tensor(df[['blend', 'fib', 'el', 'gsm', 'camp']].values, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.iters, pct_start=0.15)
    B = 24 if cfg == 'rgb_global' else args.batch
    model.train()
    for it in range(args.iters):
        idxs = [int(rng.choice(by_art[names[j]])) for j in rng.choice(len(names), B, p=aw)]
        x = sample_global(data, idxs, rng) if cfg == 'rgb_global' else sample_bag(data, idxs, rng, crop, smin, smax)
        y = Y[idxs]
        o = model(x)['out']
        # class-balanced losses for blend status and fibre, regression of elastane share and areal density
        wb = torch.where(y[:, 0] > 0.5, 0.5 / pb, 0.5 / (1 - pb))
        loss = (F.binary_cross_entropy_with_logits(o[:, 0], y[:, 0], reduction='none') * wb).mean()
        mf = ~torch.isnan(y[:, 1])
        if mf.any():
            wf = torch.where(y[mf, 1] > 0.5, 0.5 / pf, 0.5 / (1 - pf))
            loss = loss + (F.binary_cross_entropy_with_logits(o[mf, 1], y[mf, 1], reduction='none') * wf).mean()
        for j, h in ((2, 'el'), (3, 'gsm')):
            m = ~torch.isnan(y[:, j])
            if m.any():
                loss = loss + 0.5 * F.mse_loss(o[m, j], (y[m, j] - mu[h]) / sd[h])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model, mu, sd


@torch.no_grad()
def predict(model, data, cfg, idxs, bs=6):
    outs = []
    for s in range(0, len(idxs), bs):
        x = torch.stack([full_input(data, cfg, i) for i in idxs[s:s + bs]])
        outs.append(model(x)['out'])
    return torch.cat(outs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg', choices=['energy_hr', 'n_bag_hr', 'rgb_global'])
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--scale_aug', default='0.7,1.4')
    ap.add_argument('--camp_sampling', action='store_true')
    ap.add_argument('--only_fold', type=int, default=-1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = args.cfg
    data = Data(cfg)
    df = data.df
    fold = make_folds(df, args.folds, args.seed)
    out_dir = os.path.join(RUNS, cfg)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    t0 = time.time()
    for f in range(args.folds):
        if args.only_fold >= 0 and f != args.only_fold:
            continue
        sets = split_sets(df, fold, f)
        model, mu, sd = train_fold(data, cfg, sets, args, seed=args.seed * 100 + f)
        t1 = time.time()
        idx = np.where((sets != 'train') | (df.order.values <= 3))[0]
        o = predict(model, data, cfg, idx)
        o[:, 2] = o[:, 2] * sd['el'] + mu['el']
        o[:, 3] = o[:, 3] * sd['gsm'] + mu['gsm']
        d = pd.DataFrame({'seed': args.seed, 'fold': f, 'frame': idx, 'set': sets[idx]})
        for j, h in enumerate(HEADS):
            d['o_' + h] = o[:, j]
        rows.append(d)
        torch.save(model.state_dict(), os.path.join(out_dir, 'seed%d_fold%d.pt' % (args.seed, f)))
        print('%s fold %d  train %.0fs  eval %.0fs' % (cfg, f, t1 - t0, time.time() - t1), flush=True)
        t0 = time.time()
    sfx = 'seed%d' % args.seed + ('' if args.only_fold < 0 else '_f%d' % args.only_fold)
    pd.concat(rows).to_csv(os.path.join(out_dir, 'pred_%s.csv' % sfx), index=False)


if __name__ == '__main__':
    main()
