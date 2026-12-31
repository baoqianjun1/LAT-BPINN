"""Prior screening and multiscale refinement with an external PDRE callback."""
from math import erf, sqrt

import numpy as np

from .bayes import predict


def mse(a, b):
    return np.mean((a - b) ** 2, axis=(-2, -1))


def calibrate(parameters, ecgs, draws):
    """Fit the discrepancy correction on ordered, distinct validation pairs."""
    p = np.asarray(parameters, dtype=float)
    y = np.asarray(ecgs, dtype=float)
    if draws.shape[1:] != y.shape or len(p) != len(y) or len(p) < 2:
        raise ValueError("Expected aligned validation parameters, ECGs and draws")
    centre, scale = p.mean(0), p.std(0)
    if np.any(scale == 0):
        raise ValueError("Each calibration parameter must vary")
    x = np.column_stack((np.ones(len(p)), (p - centre) / scale))
    i, j = np.where(~np.eye(len(p), dtype=bool))
    truth = mse(y[i], y[j])
    # Pairwise squared distances via matrix products avoid a large 5-D array.
    flat = y.reshape(len(y), -1)
    distances = []
    for sample in draws:
        z = sample.astype(float).reshape(flat.shape)
        d = (z*z).sum(1)[:, None] + (flat*flat).sum(1) - 2 * np.einsum("ik,jk->ij", z, flat)
        distances.append(d[i, j] / flat.shape[1])
    residual = truth - np.mean(distances, axis=0)
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    design = x[i]
    beta = np.linalg.solve(np.einsum("ki,kj->ij", design, design) + penalty,
                           np.einsum("ki,k->i", design, residual))
    extra = np.mean((residual - design @ beta)**2) - np.var(distances, axis=0).mean()
    thresholds = np.quantile(truth, [.40, .25, .12])
    return centre, scale, beta, max(0., extra), thresholds


def invert(model, cp, target, simulate, calibration, seed=42, budget=500,
           max_attempts=400, per_scale=64, draws=32):
    """Return the best verified parameters, MSE and number of simulator calls."""
    rng = np.random.default_rng(seed)
    centre, scale, beta, extra, thresholds = calibration
    lo, hi = np.asarray(cp["parameter_low"]), np.asarray(cp["parameter_high"])
    target = np.asarray(target)
    if target.shape != (450, 8) or not np.isfinite(target).all():
        raise ValueError("Expected a finite [450, 8] ECG")
    if min(budget, max_attempts, per_scale, draws) < 1:
        raise ValueError("Search settings must be positive")
    cache = {}

    def propose(origin=None, step=None):
        for _ in range(10000):
            p = (rng.uniform(lo, hi) if origin is None else
                 origin + (hi - lo) * rng.normal(0, step, len(lo)))
            if (np.all((lo <= p) & (p <= hi)) and
                    p[1] - p[2] >= .005 and p[3] > p[4]):
                return p
        raise ValueError("Could not draw a feasible proposal")

    def verify(p):
        key = tuple(p)
        if key not in cache:
            y = np.asarray(simulate(p.copy()))
            if y.shape != target.shape or not np.isfinite(y).all():
                raise ValueError("Invalid simulator ECG")
            cache[key] = float(mse(y, target))
        return cache[key]

    accepted = 0
    eps = thresholds[0]
    for _ in range(max_attempts):
        p = propose()
        y = predict(model, cp, p[None], draws)[:, 0]
        d = mse(y, target)
        mu = d.mean() + beta[0] + ((p - centre) / scale) @ beta[1:]
        sigma = sqrt(max(d.var() + extra, 1e-16))
        fit = .5 * (1 + erf((eps - mu) / (sqrt(2) * sigma)))
        risk = 1 - fit if mse(y.mean(0), target) <= eps else fit
        if rng.random() < .5 * (1 + risk):
            accepted += int(verify(p) <= eps)
        if (accepted >= 100 or (accepted and len(cache) >= 256)
                or len(cache) >= min(budget, max(256, budget - 99))):
            break
    if not cache:
        raise RuntimeError("Prior screening selected no simulations")
    current = np.array(min(cache, key=cache.get))
    for eps in thresholds[1:]:
        misses = 0
        for _ in range(100):
            if not accepted or len(cache) >= budget or misses >= 3:
                break
            pool = np.array([current] + [propose(current, step)
                            for step in (.005, .015, .03, .05) for _ in range(per_scale)])
            pred = predict(model, cp, pool, draws).mean(0)
            index = mse(pred, target).argmin()
            misses += 1
            if index:
                score = verify(pool[index])
                if score <= eps and score < verify(current):
                    current = pool[index]
                    misses = 0
    best = min(cache, key=cache.get)
    return np.array(best), cache[best], len(cache)
