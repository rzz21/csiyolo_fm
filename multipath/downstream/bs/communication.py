import numpy as np
from .reconstruction import reconstruct


def codebook(cfg, size):
    u = np.arange(size)*2/size-1
    n = cfg.shape[0]
    return np.exp(1j*np.pi*np.outer(np.arange(n),u))/np.sqrt(n)


def normalized(h, mode, antennas):
    # One common scale for a channel (SU) or a group of users (MU).
    energy = np.mean(abs(h.astype(complex))**2)
    return h / max(np.sqrt(energy*(antennas if mode=='total' else 1)),1e-30)


def beam_rates(h, beams, snr, mode):
    power = abs(beams.conj().T @ normalized(h,mode,h.shape[0]))**2
    return np.log2(1+snr*power).mean(1),power.mean(1)


def beam_scores(rays, cfg, beams, method, snr, mode):
    if method == 'strongest' and len(rays.gain):
        u = rays.params[abs(rays.gain).argmax(),1]
        h = np.exp(1j*np.pi*np.arange(cfg.shape[0])*u)[:,None]
    else:
        h = reconstruct(rays,cfg)
    return beam_rates(h,beams,snr,mode)[0]


def precoder(h, method, snr, alpha):
    # [tone,user,antenna] holds conjugated channel rows h^H.
    w = h.conj().transpose(0,2,1)
    if method != 'mrt':
        gram = h @ w
        if method == 'rzf':
            reg = alpha if alpha is not None else h.shape[1]/snr
            gram += reg*np.eye(h.shape[1])
        w = w @ np.linalg.pinv(gram, hermitian=True, rcond=1e-10)
    return w / np.maximum(np.linalg.norm(w,axis=(1,2),keepdims=True),1e-30)


def rates(h, w, snr):
    power = abs(h @ w)**2
    desired = np.diagonal(power,axis1=1,axis2=2)
    return np.log2(1+desired/(power.sum(2)-desired+1/snr)).mean(0)
