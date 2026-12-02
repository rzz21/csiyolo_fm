"""CSIYOLO/A3D-inspired multi-kernel encoder and bidirectional feature pyramid.
Parameter-space detection, not xyz segmentation. Spatial axes wrap; delay does not.
"""
import torch
from torch import nn
from torch.nn import functional as F


class PadConv(nn.Module):
    def __init__(self, dim, ci, co, kernel=3, stride=1, groups=1):
        super().__init__()
        self.dim, self.pad = dim, kernel//2
        conv = nn.Conv2d if dim == 2 else nn.Conv3d
        self.conv = conv(ci, co, kernel, stride=stride, groups=groups)

    def forward(self, x):
        if self.pad:
            spatial = [0, 0]+[self.pad, self.pad]*(self.dim-1)
            x = F.pad(x, spatial, mode='circular')
            x = F.pad(x, [self.pad, self.pad]+[0, 0]*(self.dim-1))
        return self.conv(x)


class Block(nn.Module):
    def __init__(self, dim, ci, co):
        super().__init__()
        # Factorized depthwise branches keep 3D CPU validation practical.
        self.proj = PadConv(dim, ci, co, 1)
        self.branches = nn.ModuleList([PadConv(dim, co, co, k, groups=co) for k in (3, 5)])
        self.mix = PadConv(dim, co*2, co, 1)
        self.norm = nn.GroupNorm(1, co)

    def forward(self, x):
        x = F.silu(self.proj(x))
        return F.silu(self.norm(x+self.mix(torch.cat([b(x) for b in self.branches], dim=1))))


class Detector(nn.Module):
    def __init__(self, dim=2, width=8, slots=2, amp=True, single_scale=False):
        super().__init__()
        if dim not in (2, 3) or width < 1 or slots < 1:
            raise ValueError('Invalid detector dimensions')
        self.dim, self.slots, self.amp = dim, slots, amp
        self.single_scale = single_scale
        self.channels = dim+1+int(amp)
        self.spec = dict(dim=dim, width=width, slots=slots, amp=amp, single_scale=single_scale)
        self.enc0 = Block(dim, 2, width)
        self.down1 = PadConv(dim, width, width*2, 3, 2)
        self.enc1 = Block(dim, width*2, width*2)
        self.down2 = PadConv(dim, width*2, width*4, 3, 2)
        self.enc2 = Block(dim, width*4, width*4)
        self.up1 = Block(dim, width*6, width*2)
        self.up0 = Block(dim, width*3, width)
        if not single_scale:
            self.fuse1 = Block(dim, width*3, width*2)
            self.fuse2 = Block(dim, width*6, width*4)
        self.heads = nn.ModuleList([PadConv(dim, width*s, slots*self.channels, 1) for s in ((1,) if single_scale else (1, 2, 4))])
        for head in self.heads:
            with torch.no_grad():
                head.conv.bias.reshape(slots, self.channels)[:, dim] = -4.6

    def forward(self, x):
        if any(n % 4 or n < 8 for n in x.shape[2:]):
            raise ValueError('Each input axis must be >=8 and divisible by 4')
        e0 = self.enc0(x)
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        u1 = self.up1(torch.cat([e1, F.interpolate(e2, size=e1.shape[2:], mode='nearest')], 1))
        u0 = self.up0(torch.cat([e0, F.interpolate(u1, size=e0.shape[2:], mode='nearest')], 1))
        if self.single_scale:
            f = u0
            return [self.heads[0](f).reshape(f.shape[0], self.slots, self.channels, *f.shape[2:])]
        f1 = self.fuse1(torch.cat([u1, F.interpolate(u0, size=u1.shape[2:], mode='nearest')], 1))
        f2 = self.fuse2(torch.cat([e2, F.interpolate(f1, size=e2.shape[2:], mode='nearest')], 1))
        return [head(f).reshape(f.shape[0], self.slots, self.channels, *f.shape[2:])
                for head, f in zip(self.heads, (u0, f1, f2))]
