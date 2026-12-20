"""Frame cache built from the ATFID images listed in data/index.csv.

cache/rgb.npy       N x 480 x 640 x 3 uint8: frame reduced to 640 x 480, input of the colour network (cloud);
cache/n_native.npy  N x 768 x 768 int8: colour-free input at the native 1280 x 960 resolution, central crop,
                    input of the scale-energy descriptor (node) and of the colour-free network (fog).

Colour-free input: log luminance, removal of the slow component and local contrast normalisation, which makes
it invariant to I -> a * I^g; stored with step 1/Q.

Usage: python prep.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE, load_index  # noqa: E402

W, H = 640, 480
NAT = 768           # side of the central crop of the 1280 x 960 frame
EPS = 0.02          # offset under the logarithm (share of full scale)
S_HP = 6.0          # sigma of the slow component, pixels at 640 x 480
S_LCN = 12.0        # sigma of the local normalisation window
E_LCN = 0.03
Q = 24.0            # int8 quantisation step 1/Q


def frontend(rgb01, k=1.0):
    """rgb01: H x W x 3 float32 in [0, 1] -> colour-free input (H x W float32); k scales the sigmas."""
    y = rgb01.mean(2)
    lg = np.log(y + EPS)
    hp = lg - cv2.GaussianBlur(lg, (0, 0), S_HP * k)
    sd = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), S_LCN * k) + E_LCN ** 2)
    return (hp / sd).astype(np.float32)


def q8(a):
    return np.clip(np.round(a * Q), -127, 127).astype(np.int8)


def load_frame(path):
    """Frame reduced to 640 x 480, RGB uint8."""
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr.shape[1] != W or bgr.shape[0] != H:
        bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_native(path):
    """Frame at the native 1280 x 960 resolution (800 x 600 video frames are resized to it), RGB uint8."""
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr.shape[1] != 1280 or bgr.shape[0] != 960:
        bgr = cv2.resize(bgr, (1280, 960), interpolation=cv2.INTER_AREA if bgr.shape[1] > 1280 else cv2.INTER_CUBIC)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def native_input(rgb_native):
    """Colour-free input of the central NAT x NAT crop at native resolution, float32."""
    n = frontend(rgb_native.astype(np.float32) / 255.0, k=2.0)
    y0, x0 = (960 - NAT) // 2, (1280 - NAT) // 2
    return n[y0:y0 + NAT, x0:x0 + NAT]


def main():
    df = load_index()
    os.makedirs(CACHE, exist_ok=True)
    rgb = np.lib.format.open_memmap(os.path.join(CACHE, 'rgb.npy'), mode='w+', dtype=np.uint8, shape=(len(df), H, W, 3))
    nat = np.lib.format.open_memmap(os.path.join(CACHE, 'n_native.npy'), mode='w+', dtype=np.int8,
                                    shape=(len(df), NAT, NAT))
    for i, path in enumerate(df.path):
        rgb[i] = load_frame(path)
        nat[i] = q8(native_input(load_native(path)))
        if i % 100 == 0:
            print(i, len(df), flush=True)
    rgb.flush()
    nat.flush()
    print('frames', len(df), 'articles', df.specimen.nunique(), 'pieces', df.piece.nunique())


if __name__ == '__main__':
    main()
