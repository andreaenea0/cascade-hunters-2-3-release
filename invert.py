"""Signal-only inversion on the released discrete IPT bank.

Inputs are arrays in bias x gate orientation, with bias in mV and gate in V.
The constructor reads only index.csv and local IPT spectra, never a split.
"""
from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.stats import qmc
from scipy.special import ndtr

# Same inversion-symmetry registration and coarse scan as the mirror pilot.
_PAIR_U = np.r_[-np.arange(29, 1, -1), np.arange(2, 30)] / 10
_PAIR_E = np.arange(-40., 41.)
_BOX = np.array([1.5, .17, 1.5])
_STARTS = np.vstack([np.zeros(3), 2*qmc.Sobol(3, seed=2315).random_base2(m=6)-1])
_B = np.arange(-55., 56.)
_N = np.round(np.arange(-4., 4.001, .1), 3)
_SCALE = 1 + np.linspace(-.08, .08, 17)
_SHEAR = np.linspace(-1.4, 1.4, 9)
PARAMS = ('theta', 'eps', 'w0w1')


def _mirror(bias, gate, didv):
    y = gaussian_filter1d(didv, 1.5/np.median(np.diff(bias)), axis=0)
    def loss(beta):
        v, c, d = beta*_BOX
        g = v + 9.5*_PAIR_U + c*_PAIR_U**2
        if g[0] < gate[0] or g[-1] > gate[-1]:
            return 2.
        i = np.maximum(np.searchsorted(gate, g)-1, 0)
        j = np.searchsorted(bias, _PAIR_E+d)-1
        a = (g-gate[i])/(gate[i+1]-gate[i])
        f = (_PAIR_E+d-bias[j])/(bias[j+1]-bias[j])
        s = y[:, i]*(1-a) + y[:, i+1]*a
        s = (1-f[:, None])*s[j] + f[:, None]*s[j+1]
        l = np.log(np.maximum(s/np.maximum(s.mean(0, keepdims=True), 1e-14), .03))
        x = l-l.mean(0, keepdims=True)-l.mean(1, keepdims=True)+l.mean()
        odd = .5*(x-x[::-1, ::-1])
        return float(np.sum(odd*odd)/max(np.sum(x*x), 1e-20))
    order = np.argsort([loss(start) for start in _STARTS])
    initial = [_STARTS[order[0]]]
    for i in order[1:]:
        if min(np.linalg.norm(_STARTS[i]-x) for x in initial) > .5:
            initial.append(_STARTS[i])
        if len(initial) == 3:
            break
    fits = [minimize(loss, x, bounds=[(-1, 1)]*3, method='L-BFGS-B',
                     options={'maxiter': 38, 'ftol': 1e-9}) for x in initial]
    fit = min(fits, key=lambda result: result.fun)
    return fit.x*_BOX, float(fit.fun)


def _normalize(y):
    z = np.sqrt(np.maximum(gaussian_filter1d(y, 1.5, axis=-1), 0.))
    z -= z.mean(axis=-1, keepdims=True)
    return (z/np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)).astype('float32')


def _first(T, bias, gate, didv, beta):
    v, c, d = beta
    g = gate-v
    u = 2*g/(9.5+np.sqrt(9.5**2+4*c*g))
    grid = _B[None, None, :] + d + _SHEAR[:, None, None]*u[None, :, None]
    i = np.searchsorted(bias, grid)-1
    if i.min() < 0 or i.max()+1 >= len(bias):
        raise ValueError("Bias coverage too narrow for coarse alignment")
    w = (grid-bias[i])/(bias[i+1]-bias[i])
    j = np.arange(len(u))[None, :, None]
    obs = _normalize((1.-w)*didv[i, j] + w*didv[i+1, j])
    nearest = np.clip(np.rint(10*u[None, :]/_SCALE[:, None]).astype(int)+40, 0, 80)
    scores = np.zeros((len(_SCALE), len(_SHEAR), T.shape[1]), dtype='float32')
    for m in range(len(u)):
        ix, inv = np.unique(nearest[:, m], return_inverse=True)
        z = T[ix] @ obs[:, m].T
        scores += z[inv].transpose(0, 2, 1)
    scores = scores.reshape(len(_SCALE), len(_SHEAR), -1, 2)
    pos = np.argmax(scores.transpose(2, 0, 1, 3).reshape(scores.shape[2], -1), axis=1)
    a, b, w = np.unravel_index(pos, (len(_SCALE), len(_SHEAR), 2))
    s = _SCALE[a]
    start = np.array([v+0*s, 9.5*s, c*s**2, d+0*s, _SHEAR[b]*s,
                      .55+2.0*w, .035+.16*w, .035+0*s]).T
    return scores.max(axis=(0, 1, 3))/len(u), start


# Instrument nuisance scales for the Gauss-Newton step and physical limits.
NUISANCE = ('gate_center', 'lever_arm', 'curvature', 'bias_zero', 'shear',
            'energy_variance', 'c_weight', 'filling_width')
_UNIT = np.array([.4, .25, .05, .6, .3, 2., .1, .025])
_LO = np.array([-2.1, 8.3, -.21, -2.5, -1.9, 0., 0., .010])
_HI = np.array([ 2.1,10.7,  .21,  2.5,  1.9, 14., .45, .095])
_VARS = np.array([0., .8, 2.1, 4., 6.5, 10., 14.])
_ES = np.arange(-75., 76.)
_SMOOTH = 1.30
_DELTA = .13


def _prep(bias, gate, didv):
    # Avoid dependence of the final loss on the gate limits of the source.
    keep = abs(gate) <= 32.
    ie = np.flatnonzero(abs(bias) <= 60.)[::3]
    y = gaussian_filter1d(didv[:, keep], _SMOOTH/np.median(np.diff(bias)), axis=0)[ie].T
    # Exact gain invariance for positive column gains, including the floor.
    z = np.log(np.maximum(y, np.maximum(y.mean(1, keepdims=True), 1e-15)*.018))
    z -= z.mean(axis=1, keepdims=True)
    # Shared smooth transmission and tip DOS in log space, to second order.
    energy = bias[ie]
    q = np.linalg.qr(np.c_[np.ones(len(ie)), energy, energy**2])[0][:, 1:]
    return gate[keep], energy, z, q


def _weights(nu, edges, spread):
    """Integrate continuous Gaussian filling over native nearest-point cells.

    The two outer cells collect the negligible tails. Gaps in nu are retained.
    Returns cell indices, weights, and their nu and width derivatives.
    """
    center = np.searchsorted(edges, nu)
    cuts = np.clip(center[:, None]+np.arange(-2, 2), 0, len(edges)-1)
    # Pad the edge intervals by repeating spectra. Differences telescope.
    ids = np.clip(center[:, None]+np.arange(-2, 3), 0, len(edges))
    t = (edges[cuts]-nu[:, None])/spread
    cdf = ndtr(t)
    pdf = np.exp(-.5*t*t)/(np.sqrt(2*np.pi)*spread)
    w = np.diff(cdf, axis=1, prepend=0., append=1.)
    d_nu = np.diff(-pdf, axis=1, prepend=0., append=0.)
    d_s = np.diff(-pdf*t, axis=1, prepend=0., append=0.)
    return ids, np.stack([w, d_nu, d_s])


def _evaluate(bank, obs, p):
    """Robust log-lineshape loss and analytic Jacobian after gain projection."""
    edges, spec = bank
    gate, energy, target, q = obs
    v, a, c, d, h, var, r, spread = p
    root = np.sqrt(a*a+4*c*(gate-v))
    nu = 2*(gate-v)/(a+root)
    ids, W = _weights(nu, edges, spread)
    # Interpolate Gaussian variance then mix f and c orbitals.
    k = np.clip(np.searchsorted(_VARS, var)-1, 0, len(_VARS)-2)
    gap = _VARS[k+1]-_VARS[k]
    t = (var-_VARS[k])/gap
    f0, c0 = spec[k]
    f1, c1 = spec[k+1]
    cf = (1-t)*c0+t*c1
    mix = (1-t)*f0+t*f1+r*cf
    dv = ((f1-f0)+r*(c1-c0))/gap
    # Piecewise linear energy interpolation with a single per-gate shift.
    x = energy[None, :] - d - h*nu[:, None] - _ES[0]
    i = np.floor(x).astype(int)
    b = x-i
    if i.min() < 0 or i.max()+1 >= len(_ES):
        raise ValueError("Outside the profiled template range")
    # Average on the fine theory grid first. Linear interpolation commutes.
    A = np.einsum('wgn,gne->wge', W, mix[ids])
    B = np.einsum('gn,tgne->tge', W[0], np.stack((dv[ids], cf[ids])))
    all_spec = np.concatenate((A, B))
    ix = np.arange(len(gate))[:, None]
    left = all_spec[:, ix, i]
    right = all_spec[:, ix, i+1]
    y, ynu, ys, yv, yr = left + b*(right-left)
    ye = right[0]-left[0]
    g = (h*ye-ynu)/root[:, None]
    J = np.stack((g, g*nu[:, None], g*nu[:, None]**2, -ye,
                  -ye*nu[:, None], yv, yr, ys))
    J /= np.maximum(y, 1e-12)
    J *= _UNIT[:, None, None]
    model = np.log(np.maximum(y, 1e-12))
    R = np.concatenate(((target-model)[None], J))
    R -= R.mean(axis=2, keepdims=True)
    R -= ((R.mean(axis=1) @ q) @ q.T)[:, None, :]
    R = R.reshape(len(R), -1)
    resid = R[0]
    scale = np.sqrt(1+(resid/_DELTA)**2)
    loss = 2*_DELTA**2*np.mean(scale-1)
    # Pseudo-Huber via iteratively reweighted least squares.
    H = (R/scale) @ R.T / R.shape[1]
    return float(loss), H[1:, 1:], H[1:, 0]


def _fit(bank, obs, initial, rounds=6):
    p = initial
    best = np.inf
    ridge = 2e-4
    for iteration in range(rounds):
        loss, H, g = _evaluate(bank, obs, p)
        if loss < best:
            best, best_p = loss, p
            if iteration and (np.linalg.norm(g) < 1e-6):
                break
            step = np.linalg.solve(H+ridge*np.eye(len(p)), g)
            jump = np.clip(step, -1.8, 1.8)*_UNIT
            ridge = max(1e-5, ridge*.55)
        else:
            jump *= .4
            ridge *= 2
        p = np.clip(best_p+jump, _LO, _HI)
    return best, best_p


@dataclass(frozen=True)
class Fit:
    order: np.ndarray        # candidate indices in increasing stage-two loss
    losses: np.ndarray       # corresponding profiled pseudo-Huber risks
    nuisance: np.ndarray     # fitted nuisance vector of the leading candidate
    coarse: np.ndarray       # stage-one correlations in original bank order
    odd_fraction: float      # mirrored log-power diagnostic
    points: np.ndarray       # only the shortlisted physical triples

    @property
    def prediction(self):
        return dict(zip(PARAMS, self.points[0].tolist()))

    @property
    def separation(self):
        return float((self.losses[1]-self.losses[0])/max(self.losses[0], 1e-12))


class Predictor:
    """The sole constructor argument is the directory containing IPT index.csv."""
    def __init__(self, ipt: str | Path):
        ipt = Path(ipt)
        with (ipt/'index.csv').open(newline='') as f:
            index = list(csv.DictReader(f))
        self.points = np.array([[float(r[key]) for key in PARAMS] for r in index])
        coarse = []
        self.bank = []
        for row in index:
            with np.load(ipt/(row['name']+'.npz'), allow_pickle=False) as src:
                nu = np.round(src['nu'], 2)
                w = src['w']
                y = np.stack([src['A_f'], src['A_c']]).astype(float)
            if not np.allclose(w, -w[::-1]) or not np.allclose(np.diff(w), .25):
                raise ValueError("Expected symmetric 0.25-meV grid")
            pos = nu > 1e-9
            nu = np.r_[-nu[pos][::-1], nu]
            y = np.concatenate([y[:, pos, :][:, ::-1, ::-1], y], axis=1)
            i = np.argmin(abs(_N[:, None]-nu), axis=1)
            j = np.searchsorted(w, _B)
            f, c = y[:, i][:, :, j]
            coarse.extend([_normalize(f), _normalize(f+.20*c)])
            # Tabulate broadened spectra on a grid with a buffer for the kernels.
            zoom = np.abs(w) <= 95.
            keep = np.searchsorted(w[zoom], _ES)
            subset = y[:, :, zoom]
            wide = [gaussian_filter1d(subset, np.sqrt(_SMOOTH**2+var)/.25,
                                     axis=-1)[:, :, keep] for var in _VARS]
            self.bank.append((.5*(nu[1:]+nu[:-1]), np.ascontiguousarray(np.stack(wide))))
        self.T = np.stack(coarse).transpose(1, 0, 2).copy()

    def predict(self, bias, gate, didv):
        """Return a ranked fit using the three anonymous signal arrays only."""
        bias, gate, didv = [np.asarray(x, dtype=float) for x in (bias, gate, didv)]
        if (bias.ndim != 1 or gate.ndim != 1 or didv.shape != (len(bias), len(gate))
            or len(bias) < 80 or len(gate) < 40 or not all(np.isfinite(x).all() for x in (bias, gate, didv))
            or not np.all(np.diff(bias)>0) or not np.all(np.diff(gate)>0)
            or not np.allclose(np.diff(bias), np.median(np.diff(bias)), atol=2e-5)
            or gate[0] > -28 or gate[-1] < 28 or bias[0] > -65 or bias[-1] < 65
            or np.any(didv.mean(axis=0)<=0)):
            raise ValueError("Expected finite positive-mean spectra on the low-resolution grid")
        beta, odd = _mirror(bias, gate, didv)
        score, init = _first(self.T, bias, gate, didv, beta)
        top = np.argsort(-score, kind='stable')[:6]
        obs = _prep(bias, gate, didv)
        fits = [_fit(self.bank[j], obs, init[j]) for j in top]
        order = np.argsort([r[0] for r in fits])
        losses = np.array([fits[j][0] for j in order])
        idx = top[order]
        return Fit(idx, losses, fits[order[0]][1], score, odd, self.points[idx])
