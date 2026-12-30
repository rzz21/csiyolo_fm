"""Small BS-only heads. No raw CSI or labels enter feature construction."""
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from ..bs.reconstruction import ad, reconstruct


def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.ReLU(),
                         nn.Conv2d(o,o,3,padding=1),nn.ReLU())


class UNet(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.down1 = block(2,w)
        self.down2 = block(w,2*w)
        self.pool = nn.MaxPool2d(2)
        self.middle = block(2*w,4*w)
        self.up2 = nn.ConvTranspose2d(4*w,2*w,2,2)
        self.up1 = nn.ConvTranspose2d(2*w,w,2,2)
        self.decode2 = block(4*w,2*w)
        self.decode1 = block(2*w,w)
        self.out = nn.Conv2d(w,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        a = self.down1(x)
        b = self.down2(self.pool(a))
        c = self.middle(self.pool(b))
        y = self.decode2(torch.cat([self.up2(c),b],1))
        return x + self.out(self.decode1(torch.cat([self.up1(y),a],1)))


class DeepSets(nn.Module):
    def __init__(self, w, outputs, extra=0):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,64),
                                 nn.ReLU(),nn.Linear(64,w),nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2*w+4+extra,w),nn.ReLU(),nn.Linear(w,outputs))

    def forward(self,x,mask,stats):
        f = self.phi(x)*mask.unsqueeze(-1)
        mean = f.sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return self.head(torch.cat([mean,f.amax(1),stats],1))


def features(rays,cfg,method,extra=()):
    if method=='unet':
        image = ad(reconstruct(rays,cfg),cfg)
        scale = np.sqrt(np.mean(abs(image)**2)) or 1.
        return (torch.tensor(np.stack([image.real,image.imag])/scale,dtype=torch.float32), scale)
    t,u = rays.params.T
    t = t*1e6
    amp,phase = abs(rays.gain),np.angle(rays.gain)
    power = amp**2
    weights = power/max(power.sum(),1e-30)
    spread = np.sqrt(weights @ (t-weights@t)**2)
    stats = [np.log1p(len(t)),np.log10(max(power.sum(),1e-30)),t.min() if len(t) else 0,spread]
    x = np.column_stack([t,u,np.log10(amp+1e-30),np.cos(phase),np.sin(phase),rays.confidence])
    return torch.Tensor(x),torch.Tensor([*stats,*extra])


def batch_inputs(items,device):
    xs,aux = zip(*items)
    if xs[0].ndim==3:
        return (torch.stack(xs).to(device),)
    lengths = torch.tensor([len(x) for x in xs])
    padded = pad_sequence([x if len(x) else x.new_zeros(1,6) for x in xs],batch_first=True)
    mask = torch.arange(padded.shape[1])[None,:] < lengths[:,None]
    return tuple(x.to(device) for x in (padded,mask,torch.stack(aux)))
