"""Synthetic 2x2 design: {smooth, jumpy} x {axis-aligned, oblique}.

P(y = 1 | x) = sigmoid((g(x) - c) / temperature), x ~ N(0, I_d).

* axis-aligned: g depends on x through a sum of functions of single coordinates
  x_1, ..., x_k (the first k features are informative, the rest are noise).
* oblique: the same g applied to z = x Q for a random rotation Q, so every
  feature carries signal and no single coordinate is aligned with it.
* smooth: each component is sin(f u + phi), with a random frequency f and
  phase phi per component.
* jumpy: each component is a step function with ``n_steps`` random thresholds
  and alternating +1 / -1 levels, so every threshold is a real jump.

Because "oblique" is literally "axis-aligned after rotation", the two cells in
a row differ only in orientation, and the two cells in a column differ only in
smoothness. That is what lets us separate the two inductive biases.

Every ground-truth function (one per ``seed`` and smoothness) is calibrated so
the cells are equally hard:

* c is the median of g, so classes are balanced (P(y = 1) = 1/2; for the
  jumpy cells, whose g takes finitely many values, as close to 1/2 as the
  atoms allow);
* the temperature is chosen so the Bayes accuracy E[max(p, 1 - p)] equals
  ``bayes_acc``.

Without this, step functions give |g| far from 0 more often than sines, so the
jumpy cells were much easier (Bayes accuracy 0.91-0.97 vs 0.84) and often
imbalanced (as few as 7% positives). That would confound "jumpy vs smooth" with
"easy vs hard" and compress model differences near the ceiling. Because
x ~ N(0, I) is rotation invariant, g(x) and g(x Q) have the same distribution,
so the axis and oblique cells of a function share c and the temperature.
Pass ``bayes_acc=None`` to use a fixed ``temperature`` instead.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .data import Dataset
from .perturb import random_rotation_matrix

N_REFERENCE = 200_000  # draws used to calibrate c and the temperature


def _smooth(u: np.ndarray, freq: float, phase: float) -> np.ndarray:
    return np.sin(freq * u + phase)


def _jumpy(u: np.ndarray, thresholds: np.ndarray, levels: np.ndarray) -> np.ndarray:
    return levels[np.searchsorted(thresholds, u)]


def _ground_truth(seed: int, d: int, k_informative: int, n_steps: int,
                  freq_range: tuple[float, float]):
    """Rotation and component parameters, determined by ``seed`` alone."""
    g_rng = np.random.default_rng(seed)
    Q = random_rotation_matrix(d, g_rng)
    smooth, jumpy = [], []
    for _ in range(k_informative):
        smooth.append((g_rng.uniform(*freq_range), g_rng.uniform(0, 2 * np.pi)))
        th = np.sort(g_rng.normal(0, 0.8, size=n_steps))
        start = g_rng.choice([-1.0, 1.0])
        lv = start * (-1.0) ** np.arange(n_steps + 1)  # alternate: every threshold jumps
        jumpy.append((th, lv))
    return Q, smooth, jumpy


def _g(Z: np.ndarray, smooth: bool, comps_smooth, comps_jumpy) -> np.ndarray:
    g = np.zeros(len(Z))
    if smooth:
        for j, (f, ph) in enumerate(comps_smooth):
            g += _smooth(Z[:, j], f, ph)
    else:
        for j, (th, lv) in enumerate(comps_jumpy):
            g += _jumpy(Z[:, j], th, lv)
    return g / np.sqrt(len(comps_smooth))


def _bayes_acc(g_centered: np.ndarray, temperature: float) -> float:
    p = 1.0 / (1.0 + np.exp(-np.clip(g_centered / temperature, -500, 500)))
    return float(np.maximum(p, 1 - p).mean())


def _center(g: np.ndarray) -> float:
    """Median of g, moved off any atom of g.

    The jumpy g takes finitely many values. Centering exactly on one would give
    every point on that atom p = 1/2, so instead take the midpoint of the gap
    between atoms that splits the mass closest to 1/2.
    """
    vals, counts = np.unique(np.round(g, 9), return_counts=True)
    if counts.max() < 0.01 * len(g):  # continuous: plain median
        return float(np.median(g))
    below = np.cumsum(counts)[:-1] / len(g)  # mass at or below each gap
    i = int(np.argmin(np.abs(below - 0.5)))
    return float((vals[i] + vals[i + 1]) / 2)


@lru_cache(maxsize=256)
def calibrate(seed: int, smooth: bool, d: int, k_informative: int, n_steps: int,
              freq_range: tuple[float, float], bayes_acc: float) -> tuple[float, float]:
    """Return (c, temperature): balanced classes and the target Bayes accuracy."""
    Q, cs, cj = _ground_truth(seed, d, k_informative, n_steps, freq_range)
    X = np.random.default_rng([seed, 999_983]).standard_normal((N_REFERENCE, d))
    g = _g(X, smooth, cs, cj)
    c = _center(g)
    gc = g - c
    top = _bayes_acc(gc, 1e-6)  # the noiseless limit
    if bayes_acc >= top:
        raise ValueError(f"bayes_acc={bayes_acc} is above the noiseless limit {top:.3f}")
    lo, hi = 1e-4, 100.0  # Bayes accuracy decreases in the temperature
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if _bayes_acc(gc, mid) > bayes_acc else (lo, mid)
    return c, float(np.sqrt(lo * hi))


def make_synthetic(
    n: int,
    d: int = 10,
    k_informative: int = 3,
    smooth: bool = True,
    oblique: bool = False,
    temperature: float = 0.25,
    seed: int = 0,
    n_steps: int = 3,
    freq_range: tuple[float, float] = (1.0, 2.0),
    bayes_acc: float | None = 0.85,
) -> Dataset:
    """Draw a dataset from one cell of the 2x2 design.

    The function g is determined by ``seed`` alone (not n), so datasets of
    different sizes with the same seed share the same ground truth, and the
    four cells of a seed share their inputs X.
    """
    freq_range = tuple(float(f) for f in freq_range)
    Q, cs, cj = _ground_truth(seed, d, k_informative, n_steps, freq_range)
    if bayes_acc is None:
        c = 0.0
    else:
        c, temperature = calibrate(seed, smooth, d, k_informative, n_steps, freq_range,
                                   float(bayes_acc))

    x_rng = np.random.default_rng([seed, n])  # sample, independent of g
    X = x_rng.standard_normal((n, d))
    Z = X @ Q if oblique else X
    g = _g(Z, smooth, cs, cj) - c
    p = 1.0 / (1.0 + np.exp(-g / temperature))
    y = (x_rng.random(n) < p).astype(np.int64)
    tag = f"syn_{'smooth' if smooth else 'jumpy'}_{'oblique' if oblique else 'axis'}"
    return Dataset(tag, X, y)


CELLS = [
    dict(smooth=True, oblique=False),
    dict(smooth=True, oblique=True),
    dict(smooth=False, oblique=False),
    dict(smooth=False, oblique=True),
]
