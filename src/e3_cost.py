"""E3. Computational cost of the placements on a low-power CPU.

Median time per frame over 30 frames (after warm-up), one and four threads:
  decode     - decoding of a 1280 x 960 JPEG (stands for reading the sensor frame);
  frontend   - colour-free input at 1280 x 960;
  energy     - scale-energy descriptor on the central 384 x 384;
  cnn_fp32   - colour-free network on the same region (FP32);
  cnn_int8   - the same network after static INT8 quantisation (PyTorch FX, x86 backend);
  rgb_prep   - reduction to 640 x 480 and JPEG 85 (what the node does for the cloud placement);
  rgb_cloud  - colour network on 160 x 120.
Also: agreement of the INT8 network with FP32 on held-out frames (seed 0, all folds), model sizes and the size
of a decision record. Needs the images and the trained weights.
Outputs: results/e3_timing.csv, e3_int8.csv, e3_info.json.

Usage: python e3_cost.py
"""
import copy
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep  # noqa: E402
from common import RESULTS, RUNS, load_index, load_pred, save_json  # noqa: E402
from models import ZSConv, make_model  # noqa: E402

EV = 384
df = load_index()
photo = df[df.campaign.str.startswith('photo') & df.fib.notna()]
sample = photo.groupby('piece').head(1).sample(30, random_state=0)
os.makedirs(RESULTS, exist_ok=True)


def load(cfg, s, f):
    m = make_model(cfg)
    m.load_state_dict(torch.load(os.path.join(RUNS, cfg, 'seed%d_fold%d.pt' % (s, f)), map_location='cpu'))
    return m.eval()


def plain_conv(m):
    """Replace ZSConv with an ordinary Conv2d holding the centred weights (for quantisation and export)."""
    for name, ch in m.named_children():
        if isinstance(ch, ZSConv):
            c = nn.Conv2d(ch.in_channels, ch.out_channels, ch.kernel_size, ch.stride, ch.padding, bias=False)
            c.weight.data = ch.weight.data - ch.weight.data.mean(dim=(1, 2, 3), keepdim=True)
            setattr(m, name, c)
        else:
            plain_conv(ch)
    return m


class Logit(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)['out'][:, 1]


def n_crop(rgb):
    c = prep.q8(prep.native_input(rgb)).astype(np.float32) / prep.Q
    a = (prep.NAT - EV) // 2
    return torch.from_numpy(np.ascontiguousarray(c[a:a + EV, a:a + EV]))[None, None]


def quantize(model_fp32, calib):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = 'x86'
    m = Logit(plain_conv(copy.deepcopy(model_fp32))).eval()
    qm = prepare_fx(m, get_default_qconfig_mapping('x86'), example_inputs=(calib[0],))
    with torch.no_grad():
        for x in calib:
            qm(x)
    return convert_fx(qm)


def timeit(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1000


frames = [prep.load_native(p) for p in sample.path]
raw = [np.fromfile(p, dtype=np.uint8) for p in sample.path]
energy, cnn, rgbn = load('energy_hr', 0, 0), load('n_bag_hr', 0, 0), load('rgb_global', 0, 0)
calib = [n_crop(prep.load_native(p)) for p in photo[~photo.specimen.isin(sample.specimen)].sample(40, random_state=1).path]
cnn_q = quantize(cnn, calib)
cnn_f = Logit(cnn).eval()

rows = []
with torch.no_grad():
    for th in (1, 4):
        torch.set_num_threads(th)
        cv2.setNumThreads(th)
        acc = {k: [] for k in ['decode', 'frontend', 'energy', 'cnn_fp32', 'cnn_int8', 'rgb_prep', 'rgb_cloud']}
        for b, rgb in zip(raw, frames):
            acc['decode'].append(timeit(lambda: cv2.imdecode(b, cv2.IMREAD_COLOR), 3))
            acc['frontend'].append(timeit(lambda: prep.frontend(rgb.astype(np.float32) / 255.0, k=2.0), 3))
            x = n_crop(rgb)
            acc['energy'].append(timeit(lambda: energy(x)['out'], 3))
            acc['cnn_fp32'].append(timeit(lambda: cnn_f(x), 3))
            acc['cnn_int8'].append(timeit(lambda: cnn_q(x), 3))
            acc['rgb_prep'].append(timeit(lambda: cv2.imencode('.jpg', cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA),
                                                               [cv2.IMWRITE_JPEG_QUALITY, 85]), 3))
            xr = (torch.from_numpy(cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float() / 255 - 0.5) / 0.25
            xr = F.interpolate(xr[None], size=(120, 160), mode='bilinear', antialias=True, align_corners=False)
            acc['rgb_cloud'].append(timeit(lambda: rgbn(xr)['out'], 3))
        for k, v in acc.items():
            rows.append(dict(threads=th, step=k, ms_median=np.median(v), ms_p90=np.percentile(v, 90)))
        print(th, {k: round(np.median(v), 1) for k, v in acc.items()}, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, 'e3_timing.csv'), index=False)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def disk_bytes(state):
    p = os.path.join(RESULTS, '_tmp.pt')
    torch.save(state, p)
    n = os.path.getsize(p)
    os.remove(p)
    return n


info = dict(energy_params=nparams(energy), energy_trainable_head=int(energy.head.weight.numel() + energy.head.bias.numel()),
            cnn_params=nparams(cnn), rgb_params=nparams(rgbn),
            bytes_on_disk=dict(energy=disk_bytes(energy.state_dict()), cnn_fp32=disk_bytes(cnn.state_dict()),
                               rgb=disk_bytes(rgbn.state_dict()), cnn_int8=disk_bytes(cnn_q.state_dict())))

# INT8 against FP32 on held-out frames (seed 0, every fold with its own model)
pred = load_pred('n_bag_hr', 0)
pred = pred[pred.set == 'new']
pred = pred[df.fib.notna().values[pred.frame.values]]
torch.set_num_threads(4)
out = []
with torch.no_grad():
    for f, g in pred.groupby('fold'):
        m = load('n_bag_hr', 0, f)
        tr_frames = df[~df.specimen.isin(df.specimen[g.frame])].sample(40, random_state=f).path
        q = quantize(m, [n_crop(prep.load_native(p)) for p in tr_frames])
        mf = Logit(m).eval()
        saved = g.set_index('frame').o_fib
        for i in g.frame.values[::2]:
            x = n_crop(prep.load_native(df.path[i]))
            out.append(dict(fold=f, frame=i, fib=df.fib[i], fp32=float(mf(x)), int8=float(q(x)), saved=float(saved[i])))
q8 = pd.DataFrame(out)
q8.to_csv(os.path.join(RESULTS, 'e3_int8.csv'), index=False)
thr = q8.fp32.median()
rec = dict(item='AB12-0001', session='2026-10-15T09:30', cls='PES', score=1.73, frames=4, accepted=True, model='se-6p-v1')
info.update(int8_corr=float(np.corrcoef(q8.fp32, q8.int8)[0, 1]), int8_maxabs=float(np.abs(q8.fp32 - q8.int8).max()),
            fp32_vs_saved_maxabs=float(np.abs(q8.fp32 - q8.saved).max()), frames_int8_eval=int(len(q8)),
            auc_fp32=float(roc_auc_score(q8.fib, q8.fp32)), auc_int8=float(roc_auc_score(q8.fib, q8.int8)),
            decision_flips_at_median=float(((q8.fp32 > thr) != (q8.int8 > thr)).mean()),
            decision_record_bytes_json=len(json.dumps(rec, separators=(',', ':')).encode()),
            band_shares_float16_bytes_per_frame=5 * 2)
save_json(info, 'e3_info.json')
print(json.dumps(info, indent=1))
