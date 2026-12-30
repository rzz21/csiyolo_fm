"""Complex gains from observed samples only. Positions use seconds and u_y."""
import numpy as np
from scipy.optimize import minimize


def estimate_gains(y, mask, params, confidence, network_gain, cfg, args):
    p = np.asarray(params, dtype=float).copy()
    method = args.gain_method
    if not len(p) or method == 'network':
        return p, network_gain
    n, k = np.nonzero(mask)
    obs = y[n, k].astype(complex)
    norm = max(np.linalg.norm(obs), 1e-30)
    obs /= norm
    scale = np.array([cfg.bandwidth_hz, cfg.shape[0] / 2])
    initial = p * scale
    phase = 2j * np.pi * np.column_stack((-k / cfg.n_sc, n / cfg.shape[0]))
    alpha = args.ridge_alpha if method.endswith('ridge') else 0.
    penalty = np.full(len(p), alpha * len(obs) / cfg.n_sc)
    if method == 'weighted-ridge':
        penalty /= confidence + 1e-6

    def solve(x, gradient=False):
        # Separable steering factors avoid exponentiating a full dictionary.
        delay, spatial = x.reshape(-1, 2).T
        a = np.exp(2j*np.pi*np.outer(np.arange(cfg.shape[0])/cfg.shape[0], spatial))
        d = np.exp(-2j*np.pi*np.outer(np.arange(cfg.n_sc)/cfg.n_sc, delay))
        mat = (a[:, None, :] * d[None, :, :])[mask] / np.sqrt(cfg.n_sc)
        gram = mat.conj().T @ mat + np.diag(penalty)
        rhs = mat.conj().T @ obs
        if np.linalg.cond(gram) > 1e10:
            g = np.linalg.lstsq(np.vstack([mat, np.diag(np.sqrt(penalty))]),
                                np.r_[obs, np.zeros(len(p))], rcond=1e-10)[0]
        else:
            g = np.linalg.solve(gram, rhs)
        if not gradient:
            return norm * g
        residual = mat @ g - obs
        cost = np.vdot(residual, residual).real + penalty @ abs(g)**2
        # At the inner optimum the gain derivative vanishes (variable projection).
        grad = 2 * ((mat.T @ (residual.conj()[:, None] * phase)) * g[:, None]).real
        return cost, grad.ravel()

    x = initial
    if method.startswith('refine-'):
        lo = np.maximum(initial - args.refine_radius_bins, [0, -scale[1]])
        hi = np.minimum(initial + args.refine_radius_bins, [cfg.n_delay, scale[1]])
        res = minimize(solve, initial.ravel(), args=(True,), jac=True, method='L-BFGS-B',
                       bounds=list(zip(lo.ravel(), hi.ravel())),
                       options={'maxiter': args.refine_steps})
        if res.fun <= solve(initial, True)[0]:
            x = res.x.reshape(-1, 2)
    return x / scale, solve(x)
