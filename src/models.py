"""The three models compared in the paper.

energy_hr   node: scale-energy descriptor on the colour-free input at native resolution (fixed filter bank,
            trainable linear head);
n_bag_hr    fog: colour-free convolutional network of local windows on the same input;
rgb_global  cloud: colour convolutional network on the whole frame reduced to 160 x 120.

All models have four outputs (HEADS); the paper uses the fibre output.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

HEADS = ['blend', 'fib', 'el', 'gsm']


class ZSConv(nn.Conv2d):
    """Convolution with zero-sum filters and no bias: the constant component of the input is removed."""

    def forward(self, x):
        w = self.weight - self.weight.mean(dim=(1, 2, 3), keepdim=True)
        return F.conv2d(x, w, None, self.stride, self.padding)


def bag_trunk(in_ch, width):
    """Unpadded network of local windows: receptive field 21 pixels, stride 4."""
    def blk(i, o, k, s):
        return [nn.Conv2d(i, o, k, s, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    return nn.Sequential(ZSConv(in_ch, width // 2, 3, bias=False), nn.BatchNorm2d(width // 2), nn.ReLU(inplace=True),
                         *blk(width // 2, width, 3, 2), *blk(width, width, 3, 1),
                         *blk(width, 2 * width, 3, 2), *blk(2 * width, 2 * width, 3, 1),
                         *blk(2 * width, 2 * width, 1, 1))


class Branch(nn.Module):
    def __init__(self, in_ch, width):
        super().__init__()
        self.trunk = bag_trunk(in_ch, width)
        self.head = nn.Conv2d(2 * width, len(HEADS), 1)
        self.dim = 2 * width

    def forward(self, x):
        f = self.trunk(x)
        return f, self.head(f)


class BagNet(nn.Module):
    """Colour-free network of local windows; the frame output is the mean over windows."""

    def __init__(self, width=24):
        super().__init__()
        self.b = Branch(1, width)
        self.dim = self.b.dim

    def forward(self, x):
        f, z = self.b(x)
        return {'feat': f.mean((2, 3)), 'out': z.mean((2, 3))}


class GlobalNet(nn.Module):
    """Colour network of the whole frame (160 x 120): four stages with downsampling, global average pooling."""

    def __init__(self, width=16):
        super().__init__()
        layers, i = [], 3
        for o in (width, 2 * width, 4 * width, 8 * width):
            layers += [nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                       nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            i = o
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(i, len(HEADS))
        self.dim = i

    def forward(self, x):
        f = self.trunk(x).mean((2, 3))
        return {'feat': f, 'out': self.head(f)}


class ScaleEnergyNet(nn.Module):
    """Scale-energy descriptor.

    A fixed bank of difference-of-Gaussians filters (sigma 0.7 ... 22.4 pixels, five bands) is applied to the
    colour-free input; in 32 x 32 windows with step 16 the log share of each band in the total energy is
    computed, standardised and passed to a linear head. The frame output is the mean over windows. Only the
    head is trained.
    """
    SIG = [0.7, 1.4, 2.8, 5.6, 11.2, 22.4]

    def __init__(self):
        super().__init__()
        for k, sg in enumerate(self.SIG):
            r = int(3 * sg + 0.5)
            t = torch.arange(-r, r + 1).float()
            g = torch.exp(-t ** 2 / (2 * sg ** 2))
            self.register_buffer('g%d' % k, g / g.sum())
        nb = len(self.SIG) - 1
        self.norm = nn.BatchNorm2d(nb, affine=False)
        self.head = nn.Conv2d(nb, len(HEADS), 1)
        self.dim = nb

    def blur(self, x, k):
        g = getattr(self, 'g%d' % k)
        r = (len(g) - 1) // 2
        c = x.shape[1]
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), g.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(F.pad(x, (0, 0, r, r), mode='reflect'), g.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)

    def shares(self, x):
        gs = [self.blur(x, k) for k in range(len(self.SIG))]
        e = torch.cat([F.avg_pool2d((gs[k] - gs[k + 1]) ** 2, 32, 16) for k in range(len(self.SIG) - 1)], 1)
        return torch.log(e + 1e-6) - torch.log(e.sum(1, keepdim=True) + 1e-6)

    def forward(self, x):
        s = self.norm(self.shares(x))
        z = self.head(s)
        return {'feat': s.mean((2, 3)), 'out': z.mean((2, 3))}


def make_model(name):
    if name == 'energy_hr':
        return ScaleEnergyNet()
    if name == 'n_bag_hr':
        return BagNet()
    if name == 'rgb_global':
        return GlobalNet()
    raise ValueError(name)
