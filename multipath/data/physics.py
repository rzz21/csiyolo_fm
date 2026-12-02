"""One explicit convention: + spatial phase, - baseband delay phase, half-wave spacing.
H[y,z,k] = sum(g/sqrt(K) exp(j*pi*(y*uy+z*uz)) exp(-j*2*pi*k*B/K*tau)).
No second carrier phase is added. Angles are global; array points along +x.
"""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class ChannelConfig:
    array: str = 'ula'
    shape: tuple = (64, 1)
    bandwidth_hz: float = 102.4e6
    n_sc: int = 1024
    n_delay: int = 128

    def __post_init__(self):
        if self.array not in ('ula', 'upa') or len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError('Invalid array shape')
        if self.array == 'ula' and self.shape[1] != 1:
            raise ValueError('ULA must have shape [N,1]')
        if not np.isfinite(self.bandwidth_hz) or self.bandwidth_hz <= 0 or not 1 <= self.n_delay <= self.n_sc:
            raise ValueError('Invalid bandwidth or delay crop')

    @property
    def grid_shape(self):
        return (self.shape[0], self.n_delay) if self.array == 'ula' else (*self.shape, self.n_delay)

    def to_dict(self):
        return asdict(self)


def directions(raw):
    # raw columns follow v3: phase, delay, dBm, AoA az/zenith, AoD az/zenith, LOS.
    phi, theta = np.deg2rad(raw[:, 5]), np.deg2rad(raw[:, 6])
    return np.stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)], axis=1)


def gains(raw, tx_power_dbm):
    return np.sqrt(10.**((raw[:, 2]-tx_power_dbm)/10)) * np.exp(1j*np.deg2rad(raw[:, 0]))


def parameters(raw, config):
    u = directions(raw)
    return np.column_stack([raw[:, 1], u[:, 1]]) if config.array == 'ula' else np.column_stack([raw[:, 1], u[:, 1], u[:, 2]])


def steering_grid(params, config):
    y, z = np.meshgrid(np.arange(config.shape[0]), np.arange(config.shape[1]), indexing='ij')
    uz = params[:, 2] if config.array == 'upa' else np.zeros(len(params))
    return np.exp(1j*np.pi*(y.ravel()[:, None]*params[:, 1] + z.ravel()[:, None]*uz))


def synthesize(params, gain, config, allow_delay_alias=False):
    if len(params) == 0:
        return np.zeros((*config.shape, config.n_sc), dtype=np.complex64)
    if np.any(params[:, 0] < 0) or (not allow_delay_alias and np.any(params[:, 0] >= config.n_sc/config.bandwidth_hz)):
        raise ValueError('Path delay outside unambiguous OFDM interval; increase n-sc or reduce bandwidth')
    a = steering_grid(params, config)
    f = np.arange(config.n_sc)*config.bandwidth_hz/config.n_sc
    d = np.exp(-2j*np.pi*params[:, 0, None]*f[None, :])
    h = (a*(gain/np.sqrt(config.n_sc))[None, :]) @ d
    return h.reshape(*config.shape, config.n_sc).astype(np.complex64)


def angle_delay(h, config):
    ad = np.fft.ifft(np.fft.fft2(h, axes=(0, 1), norm='ortho'), axis=2, norm='ortho')
    ad = np.fft.fftshift(ad, axes=(0, 1))[..., :config.n_delay]
    return ad[:, 0] if config.array == 'ula' else ad


def to_grid(params, config):
    # fftshift makes zero direction land at N//2, also for odd N.
    coord = [((params[:, 1]*config.shape[0]/2 + config.shape[0]//2) % config.shape[0])]
    if config.array == 'upa':
        coord.append((params[:, 2]*config.shape[1]/2 + config.shape[1]//2) % config.shape[1])
    coord.append(params[:, 0]*config.bandwidth_hz)
    return np.stack(coord, axis=1)


def from_grid(coord, config):
    uy = 2*(coord[:, 0]-config.shape[0]//2)/config.shape[0]
    result = [coord[:, -1]/config.bandwidth_hz, uy]
    if config.array == 'upa':
        result.append(2*(coord[:, 1]-config.shape[1]//2)/config.shape[1])
    return np.stack(result, axis=1)


def grid_distance(a, b, shape):
    delta = np.abs(a[:, None, :]-b[None, :, :])
    for j, n in enumerate(shape[:-1]):
        delta[..., j] %= n
        delta[..., j] = np.minimum(delta[..., j], n-delta[..., j])
    return delta


def separation(params, config):
    if len(params) < 2:
        return {'near_pairs': 0, 'min_pair_grid_linf': None}
    c = to_grid(params, config)
    dist = grid_distance(c, c, config.grid_shape).max(axis=-1)
    values = dist[np.triu_indices(len(params), 1)]
    return {'near_pairs': int(np.sum(values < 1)), 'min_pair_grid_linf': float(values.min())}


def fit_gains(h, params, config, ridge=1e-8):
    """Joint complex LS without allocating a giant [ant*frequency,path] matrix."""
    if len(params) == 0:
        return np.empty(0, complex), {'condition_number': None}
    a = steering_grid(params, config)
    f = np.arange(config.n_sc)*config.bandwidth_hz/config.n_sc
    d = np.exp(-2j*np.pi*params[:, 0, None]*f[None, :]) / np.sqrt(config.n_sc)
    gram = (a.conj().T @ a) * (d.conj() @ d.T)
    rhs = np.einsum('ap,ak,pk->p', a.conj(), h.reshape(-1, config.n_sc), d.conj())
    regularizer = ridge * max(float(np.trace(gram).real/len(params)), 1e-30)
    g = np.linalg.lstsq(gram+regularizer*np.eye(len(params)), rhs, rcond=None)[0]
    cond = float(np.linalg.cond(gram))
    return g, {'condition_number': cond if np.isfinite(cond) else None}
