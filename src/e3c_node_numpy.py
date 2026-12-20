"""E3c. The node path without a deep-learning runtime (node.py: NumPy and OpenCV only).

1) exports the parameters of the seed-0 fold models of energy_hr to results/e3c_params.json (needs torch);
2) runs the node path in a fresh interpreter that never imports torch: time per step on the same 30 frames as
   in E3 (one thread), peak memory, scores of the frames of held-out articles;
3) compares these scores with the stored out-of-fold scores of the same models;
4) adds the acquisition intervals of the photographic sessions (data/sessions.csv).
Output: results/e3c.json, e3c_scores.csv.

Usage: python e3c_node_numpy.py
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def light(params_path, frames_path, out_scores, out_timing):
    import csv
    import tracemalloc

    import cv2
    import numpy as np
    import psutil

    sys.path.insert(0, HERE)
    from node import Node

    assert 'torch' not in sys.modules
    proc = psutil.Process()
    base_mb = proc.memory_info().rss / 2 ** 20
    cv2.setNumThreads(1)
    node = Node(params_path, fold=0)
    rows = list(csv.DictReader(open(frames_path, encoding='utf-8')))
    bufs = {r['path']: np.fromfile(r['path'], dtype=np.uint8) for r in rows if r['timing'] == '1'}

    def tm(fn, reps=3):
        fn()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        return float(np.median(ts)) * 1000

    acc = {'decode': [], 'front_crop': [], 'descriptor': [], 'path': []}
    for b in bufs.values():
        bgr = cv2.imdecode(b, cv2.IMREAD_COLOR)
        n = node.front(bgr)
        acc['decode'].append(tm(lambda: cv2.imdecode(b, cv2.IMREAD_COLOR)))
        acc['front_crop'].append(tm(lambda: node.front(bgr)))
        acc['descriptor'].append(tm(lambda: node.descriptor(n)))
        acc['path'].append(tm(lambda: node.score(b)))
    timing = {k: dict(ms=float(np.median(v)), p90=float(np.percentile(v, 90)), n=len(v)) for k, v in acc.items()}

    b = next(iter(bufs.values()))
    tracemalloc.start()
    node.score(b)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mi = proc.memory_info()
    node_peak = getattr(mi, 'peak_wset', mi.rss) / 2 ** 20

    with open(out_scores, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['frame', 'fold', 'light'])
        for r in rows:
            if r['fold'] != '':
                wr.writerow([r['frame'], r['fold'], '%.7f' % node.score(np.fromfile(r['path'], dtype=np.uint8), int(r['fold']))])
    json.dump(dict(timing=timing, path_arrays_peak_mb=peak / 2 ** 20, process_baseline_mb=base_mb, process_peak_mb=node_peak,
                   modules=sorted(k for k in ('numpy', 'cv2', 'torch', 'pandas', 'sklearn') if k in sys.modules),
                   numpy=np.__version__, opencv=cv2.__version__),
              open(out_timing, 'w'), indent=1)


def main():
    import subprocess

    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import roc_auc_score

    sys.path.insert(0, HERE)
    import prep
    from common import DATA, RESULTS, RUNS, load_index, load_pred, save_json
    from models import HEADS, make_model

    fib = HEADS.index('fib')
    folds = {}
    for f in range(5):
        m = make_model('energy_hr')
        m.load_state_dict(torch.load(os.path.join(RUNS, 'energy_hr', 'seed0_fold%d.pt' % f), map_location='cpu'))
        m.eval()
        folds[f] = dict(mean=m.norm.running_mean.tolist(), sd=torch.sqrt(m.norm.running_var + m.norm.eps).tolist(),
                        w=m.head.weight[fib, :, 0, 0].tolist(), b=float(m.head.bias[fib]))
    kernels = [getattr(m, 'g%d' % k).tolist() for k in range(len(m.SIG))]
    P = dict(crop=688, ev=384, q=prep.Q, eps=prep.EPS, s_hp=prep.S_HP * 2, s_lcn=prep.S_LCN * 2, e_lcn=prep.E_LCN,
             kernels=kernels, folds=folds)
    os.makedirs(RESULTS, exist_ok=True)
    pj = os.path.join(RESULTS, 'e3c_params.json')
    json.dump(P, open(pj, 'w'))
    # what the node stores for the fibre output: 5 means, 5 deviations, 5 weights, 1 bias, plus mu and sigma
    one = dict(mean=[round(v, 5) for v in folds[0]['mean']], sd=[round(v, 5) for v in folds[0]['sd']],
               w=[round(v, 5) for v in folds[0]['w']], b=round(folds[0]['b'], 5), mu=0.0, sigma=1.0)

    df = load_index()
    photo = df[df.campaign.str.startswith('photo') & df.fib.notna()]
    timing_paths = set(photo.groupby('piece').head(1).sample(30, random_state=0).path)
    pred = load_pred('energy_hr', 0)
    pred = pred[pred.set == 'new'].drop_duplicates('frame').set_index('frame')
    fr = pd.DataFrame([dict(frame=i, path=r.path, fold=int(pred.fold[i]) if i in pred.index else '',
                            timing=int(r.path in timing_paths)) for i, r in photo.iterrows()])
    fp, tj = os.path.join(RESULTS, '_e3c_frames.csv'), os.path.join(RESULTS, '_e3c_timing.json')
    sc = os.path.join(RESULTS, 'e3c_scores.csv')
    fr.to_csv(fp, index=False)
    subprocess.run([sys.executable, os.path.abspath(__file__), '--light', pj, fp, sc, tj], check=True)
    T = json.load(open(tj))
    os.remove(fp)
    os.remove(tj)

    s = pd.read_csv(sc).set_index('frame')
    s['saved'] = pred.o_fib.reindex(s.index).values
    s['fib'] = df.fib.reindex(s.index).values
    d = (s.light - s.saved).abs()
    thr = s.saved.median()
    res = dict(T, frames_compared=int(len(s)), corr=float(np.corrcoef(s.light, s.saved)[0, 1]),
               maxabs=float(d.max()), meanabs=float(d.mean()), sd_saved=float(s.saved.std()),
               flips_at_median=float(((s.light > thr) != (s.saved > thr)).mean()),
               auc_saved=float(roc_auc_score(s.fib, s.saved)), auc_light=float(roc_auc_score(s.fib, s.light)),
               model_json_bytes=len(json.dumps(one, separators=(',', ':')).encode()), model_numbers=16 + 2)
    ses = pd.read_csv(os.path.join(DATA, 'sessions.csv'))
    ses = ses[ses.campaign.str.startswith('photo')]
    res.update(sessions=int(len(ses)), interval_median_s=float(ses.median_interval_s.median()),
               interval_p10_median_s=float(ses.p10_interval_s.median()), interval_p10_min_s=float(ses.p10_interval_s.min()))
    save_json(res, 'e3c.json')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--light':
        light(*sys.argv[2:6])
    else:
        main()
