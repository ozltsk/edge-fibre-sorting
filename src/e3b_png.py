"""E3b. Cost of the lossless fog uplink: PNG encoding of the grey central 768 x 768 crop on the node and decoding
on the server; colour-free input computed on a 688 x 688 crop only (one thread, the same 30 frames as in E3).
Appends the rows png_encode, png_decode and frontend_crop to results/e3_timing.csv.

Usage: python e3b_png.py
"""
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep  # noqa: E402
from common import RESULTS, load_index  # noqa: E402

df = load_index()
photo = df[df.campaign.str.startswith('photo') & df.fib.notna()]
sample = photo.groupby('piece').head(1).sample(30, random_state=0)
cv2.setNumThreads(1)
C = 688         # central 384 plus a margin of 152 pixels (4 sigma of both blurs: 48 + 96)


def timeit(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1000


enc, dec, size, fcrop, fdiff = [], [], [], [], []
for p in sample.path:
    rgb = prep.load_native(p)
    y0, x0 = (960 - C) // 2, (1280 - C) // 2
    sub = np.ascontiguousarray(rgb[y0:y0 + C, x0:x0 + C])
    fcrop.append(timeit(lambda: prep.frontend(sub.astype(np.float32) / 255.0, k=2.0)))
    a = prep.frontend(sub.astype(np.float32) / 255.0, k=2.0)[(C - 384) // 2:(C + 384) // 2, (C - 384) // 2:(C + 384) // 2]
    b = prep.frontend(rgb.astype(np.float32) / 255.0, k=2.0)[480 - 192:480 + 192, 640 - 192:640 + 192]
    fdiff.append(float(np.abs(a - b).max()))
    g = np.ascontiguousarray(np.round(rgb.astype(np.float32).mean(2)).astype(np.uint8)[96:96 + 768, 256:256 + 768])
    P = [cv2.IMWRITE_PNG_COMPRESSION, 9]
    enc.append(timeit(lambda: cv2.imencode('.png', g, P)))
    buf = cv2.imencode('.png', g, P)[1]
    size.append(len(buf))
    dec.append(timeit(lambda: cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)))
path = os.path.join(RESULTS, 'e3_timing.csv')
t = pd.read_csv(path)
t = t[~t.step.isin(['png_encode', 'png_decode', 'frontend_crop'])]
t = pd.concat([t, pd.DataFrame([dict(threads=1, step=k, ms_median=np.median(v), ms_p90=np.percentile(v, 90))
                                for k, v in (('png_encode', enc), ('png_decode', dec), ('frontend_crop', fcrop))])])
t.to_csv(path, index=False)
print('frontend on the %d x %d crop %.1f ms, max |difference| from the full frame in the central 384: %.2e'
      % (C, C, np.median(fcrop), max(fdiff)))
print('png encode %.1f ms, decode %.1f ms, size %.0f kB' % (np.median(enc), np.median(dec), np.median(size) / 1024))
