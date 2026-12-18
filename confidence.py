"""Finite-grid conformal sets and simultaneous calibration-curve bands.

All quantiles are frozen on two separate synthetic calibration streams. The fit
itself never reads labels. No posterior distribution or Gaussian noise is assumed.
"""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import json
import math
import numpy as np

from invert import Fit, PARAMS, NUISANCE, Predictor

HERE = Path(__file__).resolve().parent
ALPHA = .05
GATE_UNIT = .25       # V
ENERGY_UNIT = .20     # meV


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def quantile(scores):
    # Conservative order statistic, with the usual extra point at infinity.
    k = math.ceil((len(scores)+1)*(1-ALPHA))
    return float(np.sort(np.r_[scores, np.inf])[k-1])


def candidate_ratio(losses, order, truth):
    if truth not in order:
        return np.inf
    rank = list(order).index(truth)
    return float(losses[rank]/max(losses[0], 1e-12))


def quality(losses, odd):
    # Larger = atypical. The 5% cutoff comes from nominal calibration alone.
    gap = (losses[1]-losses[0])/max(losses[0], 1e-12)
    return max(float(losses[0])/.015, float(odd)/.03, 1.5/max(gap, 1e-9))


def curve_error(fitted, actual):
    """Exact sup errors of quadratic V(nu) and linear dE(nu) on [-3,3]."""
    v, a, c, d, h = (np.asarray(fitted)-np.asarray(actual))[:5]
    gate = max(abs(v-3*a+9*c), abs(v+3*a+9*c))
    if c and abs(a) <= 6*abs(c):
        gate = max(gate, abs(v-a*a/(4*c)))
    return np.array([gate, abs(d)+3*abs(h)])


def calibrate():
    paths = {k: HERE/'raw'/(k+'_cal.json') for k in ('nominal', 'blend')}
    draws = {k: json.loads(p.read_text()) for k, p in paths.items()}
    estimator = _digest(HERE/'invert.py')
    for key, block in draws.items():
        assert block['phase'] == key+'_cal'
        assert block['estimator_sha256'] == estimator
        assert len(block['rows']) == 640
    limits = {}
    for key, block in draws.items():
        ratios = [candidate_ratio(r['losses'], r['order'], r['truth']) for r in block['rows']]
        limits[key] = quantile(ratios)
    nominal = draws['nominal']['rows']
    shifts = np.array([curve_error(r['nuisance'], r['nuisance_truth']) for r in nominal])
    curves = quantile((shifts/[GATE_UNIT, ENERGY_UNIT]).max(axis=1))
    reference = sorted(quality(r['losses'], r['odd']) for r in nominal)
    frozen = dict(alpha=ALPHA, estimator_sha256=estimator, calibration_code_sha256=_digest(__file__),
                  simulation_sha256={k: _digest(p) for k, p in paths.items()},
                  ratio_limits=limits, gate_radius_V=GATE_UNIT*curves,
                  energy_radius_meV=ENERGY_UNIT*curves, quality_reference=reference)
    (HERE/'calibration.json').write_text(json.dumps(frozen, indent=2, allow_nan=False)+'\n')
    print({k: v for k, v in frozen.items() if k != 'quality_reference'})


class Confidence:
    def __init__(self, points, path=HERE/'calibration.json'):
        frozen = json.loads(Path(path).read_text())
        if frozen['estimator_sha256'] != _digest(HERE/'invert.py'):
            raise ValueError('Estimator changed since calibration')
        if frozen['calibration_code_sha256'] != _digest(__file__):
            raise ValueError('Confidence method changed since calibration')
        self.points = np.asarray(points)
        self.ratio = max(frozen['ratio_limits'].values())
        self.reference = np.asarray(frozen['quality_reference'])
        self.gate_radius = frozen['gate_radius_V']
        self.energy_radius = frozen['energy_radius_meV']
        self.alpha = frozen['alpha']

    def summarize(self, order, losses, odd):
        order, losses = np.asarray(order), np.asarray(losses)
        chosen = order[losses <= self.ratio*max(losses[0], 1e-12)]
        radius = np.abs(self.points[chosen]-self.points[order[0]]).max(axis=0)
        q = quality(losses, odd)
        p = (1+int(np.count_nonzero(self.reference >= q)))/(1+len(self.reference))
        return chosen, radius, p

    def report(self, fit: Fit):
        chosen, radius, p = self.summarize(fit.order, fit.losses, fit.odd_fraction)
        # Equivalent half-radii for the challenge's optional 2-sigma checks.
        # These are discrete conformal widths, not posterior standard deviations.
        sigma = dict(zip((s+'_sigma' for s in PARAMS), (radius/2).tolist()))
        return dict(**fit.prediction, **sigma, prediction_set=self.points[chosen].tolist(),
                    nominal_p=p, atypical=p <= self.alpha, fit_loss=float(fit.losses[0]),
                    relative_loss_gap=fit.separation, odd_fraction=fit.odd_fraction,
                    nuisance=dict(zip(NUISANCE, fit.nuisance.tolist())),
                    nominal_curve_radii=dict(gate_V=self.gate_radius,
                                              bias_meV=self.energy_radius, abs_nu_max=3))


class CalibratedPredictor:
    """Load a fixed bank once. Supply only arrays for every subsequent prediction."""
    def __init__(self, ipt):
        self.model = Predictor(ipt)
        self.confidence = Confidence(self.model.points)

    def predict(self, bias, gate, didv):
        return self.confidence.report(self.model.predict(bias, gate, didv))


if __name__ == '__main__':
    calibrate()
