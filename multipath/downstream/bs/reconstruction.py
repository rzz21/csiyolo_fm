"""Physical decoder and residual AD correction in the original CSI scale."""
import numpy as np
from multipath.data.physics import angle_delay, synthesize


def reconstruct(rays, cfg):
    return synthesize(rays.params, rays.gain, cfg)[:,0]


def ad(h, cfg):
    return angle_delay(h[:,None,:], cfg)


def invert(x, cfg):
    padded = np.pad(x, ((0,0),(0,cfg.n_sc-cfg.n_delay)))
    return np.fft.ifft(np.fft.ifftshift(np.fft.fft(padded, axis=1, norm='ortho'),
                                       axes=0), axis=0, norm='ortho')


def extrapolate(rays, cfg, antennas=0, subcarriers=0):
    # Keep the original frequency spacing, phase origin and 1/sqrt(K) normalization.
    n = np.arange(cfg.shape[0],cfg.shape[0]+antennas) if antennas else np.arange(cfg.shape[0])
    k = np.arange(cfg.n_sc,cfg.n_sc+subcarriers) if subcarriers else np.arange(cfg.n_sc)
    a = np.exp(1j*np.pi*np.outer(n,rays.params[:,1]))
    d = np.exp(-2j*np.pi*cfg.bandwidth_hz/cfg.n_sc*np.outer(rays.params[:,0],k))
    return (a*rays.gain) @ d / np.sqrt(cfg.n_sc)
