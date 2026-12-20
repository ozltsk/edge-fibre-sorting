"""Collects the numbers reported in the paper into results/summary.json.

Item-level 95% intervals of AUC and Balanced Accuracy are computed here, for every experiment on the same article
resamples (common.boot_draws). Experiments whose outputs are missing in results/ are skipped.

Usage: python summary.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUTUMN, K, RESULTS, ROLES, SEEDS, bal_acc, boot_draws, load_index, load_pred, resample_index, train_stats  # noqa: E402

DR = boot_draws()
S = {}


def path(name):
    return os.path.join(RESULTS, name)


def st_auc(d, col='s'):
    v = [roc_auc_score(q.fib, q[col]) for _, q in d.groupby('seed') if q.fib.nunique() == 2]
    return np.mean(v) if v else np.nan


def st_ba(d, col='dec'):
    v = [bal_acc(q.fib, q[col]) for _, q in d.groupby('seed') if q.fib.nunique() == 2]
    return np.mean(v) if v else np.nan


def boot(d, sc, stat):
    spec = d.specimen.values
    v = []
    for dr in DR[sc]:
        x = d.iloc[resample_index(spec, dr)]
        if x.fib.nunique() == 2:
            v.append(stat(x))
    v = np.array([a for a in v if a == a])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def scope(d, sc):
    return d if sc == 'all' else d[d.camp == AUTUMN]


def with_ci(d, sc):
    return dict(auc=float(st_auc(d)), auc_ci=boot(d, sc, st_auc), ba=float(st_ba(d)), ba_ci=boot(d, sc, st_ba))


# data
df = load_index()
lab = df[df.fib.notna()]
S['data'] = dict(frames=int(len(df)), articles=int(df.specimen.nunique()), pieces=int(df.piece.nunique()),
                 fib_frames=int(len(lab)), fib_articles=int(lab.specimen.nunique()), fib_pieces=int(lab.piece.nunique()),
                 pes_articles=int(lab[lab.fib == 1].specimen.nunique()), pa_articles=int(lab[lab.fib == 0].specimen.nunique()),
                 pes_pieces=int(lab[lab.fib == 1].piece.nunique()), pa_pieces=int(lab[lab.fib == 0].piece.nunique()),
                 by_campaign={c: dict(articles=int(g.specimen.nunique()), pieces=int(g.piece.nunique()), frames=int(len(g)),
                                      pes_articles=int(g[g.fib == 1].specimen.nunique()),
                                      pes_pieces=int(g[g.fib == 1].piece.nunique()),
                                      pa_articles=int(g[g.fib == 0].specimen.nunique()))
                              for c, g in lab.groupby('campaign')},
                 frames_per_piece=sorted(df.groupby('piece').size().unique().tolist()))

# E1: uplink formats (frame scores standardised with the training frames of the fold)
if os.path.exists(path('e1_uplink.csv')):
    e1 = pd.read_csv(path('e1_uplink.csv'))
    out = []
    for cfg in ROLES.values():
        for s in SEEDS:
            p = load_pred(cfg, s)
            st = train_stats(p)
            fold = p[p.set == 'new'].set_index('frame').fold
            col = '%s_s%d' % (cfg, s)
            conds = [c for c in e1.cond.unique() if c.endswith('640') == (cfg == 'rgb_global')]
            base = e1[e1.cond == ('orig640' if cfg == 'rgb_global' else 'orig')].set_index('frame')[col]
            for c in conds:
                g = e1[e1.cond == c].copy()
                f = fold.reindex(g.frame).values
                mu, sd = st['mean'].reindex(f).values, st['std'].reindex(f).values
                z = (g[col].values - mu) / sd
                zb = (base.reindex(g.frame).values - mu) / sd
                g['z'] = z
                it = g.groupby('piece').agg(z=('z', 'mean'), fib=('fib', 'first'), camp=('campaign', 'first'))
                au = it[it.camp == AUTUMN]
                out.append(dict(model=cfg, seed=s, cond=c, kB=g.bytes.median() / 1024,
                                auc_all=roc_auc_score(it.fib, it.z), auc_autumn=roc_auc_score(au.fib, au.z),
                                flips=float(((z > 0) != (zb > 0)).mean()), shift=float(np.mean(z - zb)),
                                shift_pes=float(np.mean((z - zb)[g.fib.values == 1])), shift_sd=float(np.std(z - zb))))
    e1s = pd.DataFrame(out)
    e1s.to_csv(path('e1_summary.csv'), index=False)
    agg = e1s.groupby(['model', 'cond'])[['kB', 'auc_all', 'auc_autumn', 'flips', 'shift', 'shift_pes']].mean()
    S['e1'] = {f'{m}|{c}': {k: float(v) for k, v in r.items()} for (m, c), r in agg.iterrows()}
    first = e1.drop_duplicates('frame')
    S.update(e1_frames=int(e1.frame.nunique()), e1_pieces=int(e1.piece.nunique()),
             e1_png_gray_full_kB=float(first.png_gray_full.median() / 1024),
             e1_png_gray_crop_kB=float(first.png_gray_crop.median() / 1024))

# E2: fixed protocol, stopping rule, item-level quality of the three placements
fx = pd.read_csv(path('e2_fixed_k.csv'))
S['e2_fixed'] = {f'{m}|{md}|{sc}|{k}': dict(auc=float(g.auc_random.mean()), ba=float(g.ba_random.mean()),
                                            auc_capture=float(g.auc_capture.mean()), ba_capture=float(g.ba_capture.mean()))
                 for (md, m, sc, k), g in fx.groupby(['mode', 'model', 'scope', 'k'])}
sq = pd.read_csv(path('e2_sequential.csv'))
sq = sq[sq.th_acc == 0.0]
S['e2_seq'] = {f'{md}|{sc}|{ts}': dict(frames=float(g.frames.mean()), ba=float(g.ba_forced.mean()))
               for (md, sc, ts), g in sq.groupby(['mode', 'scope', 'th_stop'])}
fr = pd.read_csv(path('e2_frames_calibrated.csv'))
fr = fr[fr.order <= K]
its = fr.groupby(['mode', 'role', 'seed', 'piece']).agg(s=('lo', 'mean'), fib=('fib', 'first'), specimen=('specimen', 'first'),
                                                     camp=('campaign', 'first')).reset_index()
its['dec'] = (its.s > 0).astype(int)
S['e2_items'], S['e2_by_campaign'] = {}, {}
for (mode, role), g in its.groupby(['mode', 'role']):
    for sc in ('all', 'autumn'):
        x = scope(g, sc)
        S['e2_items'][f'{mode}|{role}|{sc}'] = dict(with_ci(x, sc), n_items=int(x.piece.nunique()),
                                                    n_articles=int(x.specimen.nunique()))
    for c, q in g.groupby('camp'):
        y, yh = q.fib.astype(int).values, q.dec.values
        S['e2_by_campaign'][f'{mode}|{role}|{c}'] = dict(sens=float((yh[y == 1] == 1).mean()) if (y == 1).any() else None,
                                                         spec=float((yh[y == 0] == 0).mean()) if (y == 0).any() else None)

# E2b-E2f
sel = pd.read_csv(path('e2b_selective.csv'))
S['e2b'] = {f'{md}|{sc}|{pl}|{c}': float(g.ba.mean()) for (md, sc, pl, c), g in sel.groupby(['mode', 'scope', 'placement', 'coverage'])}
cap = pd.read_csv(path('e2c_capture.csv')).groupby(['order', 'scope', 'th'])[['frames', 'ba']].mean()
S['e2c'] = {f'{o}|{sc}|{th}': dict(frames=float(r.frames), ba=float(r.ba)) for (o, sc, th), r in cap.iterrows()}
bud = pd.read_csv(path('e2d_budget.csv'))
S['e2d'] = {'%s|%s|%s|%s' % (r.order, r.scope, r.rule, r.th): dict(frames=float(r.frames), ba=float(r.ba), ba_fixed_eq=float(r.ba_fixed_eq),
                                                                     diff=float(r.diff), diff_lo=float(r.diff_lo), diff_hi=float(r.diff_hi))
            for r in bud.itertuples()}
S['e2d_hist'] = {'%s|%s|%s' % (r['order'], r['scope'], r['th']): [float(r['k%d' % (j + 1)]) for j in range(K)]
                 for r in pd.read_csv(path('e2d_frames_hist.csv')).to_dict('records')}
S['e2d_extra'] = json.load(open(path('e2d_extra.json'), encoding='utf-8'))
cb = pd.read_csv(path('e2e_campaign_items.csv'))
S['e2e'] = json.load(open(path('e2e.json'), encoding='utf-8'))
for sc in ('all', 'autumn'):
    S['e2e']['campaign|' + sc] = with_ci(scope(cb, sc), sc)
for (mode, role), g in its.groupby(['mode', 'role']):
    j = g.merge(cb[['seed', 'piece', 's']], on=['seed', 'piece'], suffixes=('', '_c'))

    def dstat(x):
        return st_auc(x) - st_auc(x, 's_c')
    S['e2e']['diff|%s|%s' % (mode, role)] = dict(auc=float(dstat(j)), ci=boot(j, 'all', dstat))
if os.path.exists(path('e2f.json')):
    e2f = json.load(open(path('e2f.json'), encoding='utf-8'))
    for k, v in e2f.items():
        v.update(d_auc=v['auc'] - S['e2_items'][k]['auc'], d_ba=v['ba'] - S['e2_items'][k]['ba'])
    for q in ('auc', 'ba'):
        e2f['max_abs_d_' + q] = max(abs(v['d_' + q]) for v in e2f.values() if isinstance(v, dict))
        e2f['max_abs_d_%s_node' % q] = max(abs(v['d_' + q]) for k, v in e2f.items() if isinstance(v, dict) and '|node|' in k)
    S['e2f'] = e2f

# E1b: the same descriptor in the three placements
if os.path.exists(path('e1b.json')):
    S['e1b'] = json.load(open(path('e1b.json'), encoding='utf-8'))
    eb = pd.read_csv(path('e1b_items.csv'))
    eb['dec'] = (eb.s > 0).astype(int)
    for (mode, cond), g in eb.groupby(['mode', 'cond']):
        for sc in ('all', 'autumn'):
            S['e1b']['%s|%s|%s' % (mode, cond, sc)] = with_ci(scope(g, sc), sc)

# E3: cost
if os.path.exists(path('e3_info.json')):
    S['e3_info'] = json.load(open(path('e3_info.json'), encoding='utf-8'))
    t = pd.read_csv(path('e3_timing.csv'))
    S['e3_timing'] = {f'{r.step}|{r.threads}': dict(ms=float(r.ms_median), p90=float(r.ms_p90)) for r in t.itertuples()}
if os.path.exists(path('e3c.json')):
    S['e3c'] = json.load(open(path('e3c.json'), encoding='utf-8'))
S['boot'] = dict(n=len(DR['all']), source='results/boot_articles.json')

json.dump(S, open(path('summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('written', path('summary.json'))
