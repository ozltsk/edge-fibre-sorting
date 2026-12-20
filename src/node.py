"""The sensor-node path with NumPy and OpenCV only (no deep-learning runtime).

Decode the frame, colour-free input on the 688 x 688 central crop, 8-bit quantisation, difference-of-Gaussians
bank on the central 384 x 384, log band shares in 32 x 32 windows, standardisation and the linear head of the
fibre output. The parameters are exported from a trained energy_hr model by e3c_node_numpy.py.
"""
import json

import cv2
import numpy as np


class Node:
    def __init__(self, params, fold=0):
        P = json.load(open(params)) if isinstance(params, str) else params
        self.C, self.EV, self.Q = P['crop'], P['ev'], P['q']
        self.eps, self.s_hp, self.s_lcn, self.e_lcn = P['eps'], P['s_hp'], P['s_lcn'], P['e_lcn']
        self.ker = [np.asarray(k, np.float32) for k in P['kernels']]
        self.models = {int(f): dict(mean=np.asarray(v['mean'], np.float32), sd=np.asarray(v['sd'], np.float32),
                                    w=np.asarray(v['w'], np.float32), b=np.float32(v['b'])) for f, v in P['folds'].items()}
        self.fold = fold

    def front(self, bgr):
        """Colour-free input of the central C x C crop."""
        h, w = bgr.shape[:2]
        C = self.C
        y0, x0 = (h - C) // 2, (w - C) // 2
        y = bgr[y0:y0 + C, x0:x0 + C].astype(np.float32).mean(2) / np.float32(255.0)
        lg = np.log(y + np.float32(self.eps))
        hp = lg - cv2.GaussianBlur(lg, (0, 0), self.s_hp)
        sd = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), self.s_lcn) + np.float32(self.e_lcn ** 2))
        return hp / sd

    def descriptor(self, n, fold=None):
        """Score (raw fibre output) of the model of the given fold for the colour-free input n."""
        m = self.models[self.fold if fold is None else fold]
        EV, Q = self.EV, self.Q
        a = (self.C - EV) // 2
        x = np.clip(np.round(n[a:a + EV, a:a + EV] * Q), -127, 127).astype(np.float32) / np.float32(Q)
        g = [cv2.sepFilter2D(x, cv2.CV_32F, k, k, borderType=cv2.BORDER_REFLECT_101) for k in self.ker]
        nb = EV // 16
        e = []
        for k in range(len(g) - 1):
            b = ((g[k] - g[k + 1]) ** 2).reshape(nb, 16, nb, 16).sum((1, 3))                 # 16 x 16 blocks
            e.append((b[:-1, :-1] + b[1:, :-1] + b[:-1, 1:] + b[1:, 1:]) / np.float32(1024.0))  # 32 x 32, step 16
        e = np.stack(e)
        q = np.log(e + np.float32(1e-6)) - np.log(e.sum(0, keepdims=True) + np.float32(1e-6))
        qh = (q - m['mean'][:, None, None]) / m['sd'][:, None, None]
        return float((m['w'][:, None, None] * qh).sum(0).mean() + m['b'])

    def score(self, buf, fold=None):
        """Encoded frame (bytes as a uint8 array) -> score."""
        return self.descriptor(self.front(cv2.imdecode(buf, cv2.IMREAD_COLOR)), fold)
