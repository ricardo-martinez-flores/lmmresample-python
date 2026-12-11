"""Calibration of permutation and Wald tests in the user's own design:
responses are simulated from the fitted model with the tested effect set to
zero, and both tests are run on each simulated data set."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as st

from .engines import FreedmanLaneEngine, RelabelEngine
from .exchange import Exchange
from .lmm import LMMResult, fit_design
from .perm import _check_space, perm_pvalue, resolve_test, statistic


def _null_simulator(model: LMMResult, coefs, null, ar1, series, time):
    d = model.design
    beta = model.beta.copy()
    for c in coefs:
        beta[d.x_names.index(c)] = 0.0
    eta = d.X @ beta
    sigma = model.sigma
    theta = model.theta.copy()
    if null == "sharp":
        before = theta.copy()
        for b in d.blocks:
            pos = b.theta_offset
            for c in range(b.k):
                for r in range(c, b.k):
                    if b.columns[r] in coefs:
                        theta[pos] = 0.0
                    pos += 1
        if np.array_equal(before, theta):
            warnings.warn("The model has no random slope for the tested term; "
                          "the sharp and mean nulls are identical.", stacklevel=3)
    Ts = d.templates(theta)
    data = model.data
    if ar1 is not None:
        if series is None or time is None:
            raise ValueError("`series` and `time` are required with `ar1`.")
        order = np.lexsort((data[time].to_numpy(), data[series].astype(str).to_numpy()))
        s_ord = data[series].astype(str).to_numpy()[order]
        starts = np.concatenate([[True], s_ord[1:] != s_ord[:-1]])
        innov = np.sqrt(1 - ar1**2)

    def simulate(rng):
        u = rng.normal(0, sigma, d.q)
        b = np.empty(d.q)
        for blk, T in zip(d.blocks, Ts):
            sl = slice(blk.offset, blk.offset + blk.size)
            b[sl] = (u[sl].reshape(blk.n_levels, blk.k) @ T.T).ravel()
        y = eta + d.Z @ b
        if ar1 is None:
            return y + rng.normal(0, sigma, d.n)
        z = rng.standard_normal(d.n)
        e = np.empty(d.n)
        e[0] = z[0]
        for i in range(1, d.n):
            e[i] = z[i] if starts[i] else ar1 * e[i - 1] + innov * z[i]
        out = np.empty(d.n)
        out[order] = sigma * e
        return y + out

    return simulate


def _one(model, test, term, unit, exchange, time, B, simulate, seed):
    rng = np.random.default_rng(seed)
    fail = (np.nan, np.nan, 0)
    y = simulate(rng)
    data = model.data.copy()
    data[model.design.parsed.response] = y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sim = fit_design(model.design, y, reml=model.reml, start=model.theta,
                             formula=model.formula, data=data, warn=False)
        except Exception:  # noqa: BLE001
            return fail
        if not sim.converged:
            return fail
        obs = statistic(sim, test.coefs, test.type)
        p_wald = (st.chi2.sf(obs, len(test.coefs)) if test.type == "chi2"
                  else 2 * st.norm.sf(abs(obs)))
        try:
            eng = (RelabelEngine(sim, test.variable, unit, exchange) if test.method == "relabel"
                   else FreedmanLaneEngine(sim, term, unit, exchange, time=time))
        except Exception:  # noqa: BLE001
            return fail
        draws = eng.draw(B, rng)
        null = []
        for b in range(B):
            try:
                f = eng.refit(draws, b)
                null.append(statistic(f, test.coefs, test.type) if f.converged else np.nan)
            except Exception:  # noqa: BLE001
                null.append(np.nan)
    null = np.array(null)
    null = null[~np.isnan(null)]
    alt = "greater" if test.type == "chi2" else "two-sided"
    return perm_pvalue(obs, null, alt), p_wald, len(null)


def _rejection(pvalues: dict, alpha: float) -> pd.DataFrame:
    rows = []
    for name, p in pvalues.items():
        p = p[~np.isnan(p)]
        k, n = int(np.sum(p <= alpha)), len(p)
        if n == 0:
            rows.append(dict(method=name, rejection=np.nan, lower=np.nan, upper=np.nan, n=0))
            continue
        ci = st.binomtest(k, n).proportion_ci(method="exact")
        rows.append(dict(method=name, rejection=k / n, lower=ci.low, upper=ci.high, n=n))
    return pd.DataFrame(rows)


@dataclass
class CalibrationResult:
    rejection: pd.DataFrame
    p_perm: np.ndarray = field(repr=False)
    p_wald: np.ndarray = field(repr=False)
    B_used: np.ndarray = field(repr=False)
    uniformity: float = np.nan
    alpha: float = 0.05
    term: str = ""
    method: str = ""
    null: str = "mean"
    n_sim: int = 0
    B: int = 0

    def __repr__(self) -> str:
        tab = self.rejection.copy()
        for c in ("rejection", "lower", "upper"):
            tab[c] = tab[c].map(lambda x: f"{100 * x:.1f}%")
        return (f"Calibration of the tests of `{self.term}` under the {self.null} null "
                f"({self.n_sim} simulated data sets, {self.B} permutations each)\n\n"
                f"Rejection rate at alpha = {self.alpha}:\n{tab.to_string(index=False)}\n\n"
                f"Uniformity of permutation p-values (Kolmogorov-Smirnov): "
                f"p = {self.uniformity:.3f}")


def perm_calibrate(
    model: LMMResult,
    term: str,
    unit: str,
    exchange: Exchange,
    coef=None,
    method: str = "auto",
    null: str = "mean",
    ar1: float | None = None,
    series: str | None = None,
    time: str | None = None,
    n_sim: int = 200,
    B: int = 199,
    alpha: float = 0.05,
    seed: int | None = None,
    n_jobs: int = 1,
) -> CalibrationResult:
    """Rejection rate of the permutation and Wald tests under the null in the
    user's design (data simulated from the fitted model without the effect)."""
    if null not in ("mean", "sharp"):
        raise ValueError("`null` must be 'mean' or 'sharp'.")
    if ar1 is not None and not 0 <= ar1 < 1:
        raise ValueError("`ar1` must be in [0, 1).")
    test = resolve_test(model, term, coef, method, unit=unit)
    eng = (RelabelEngine(model, test.variable, unit, exchange) if test.method == "relabel"
           else FreedmanLaneEngine(model, term, unit, exchange, time=time))
    _check_space(eng.space, B, exchange, unit)
    simulate = _null_simulator(model, test.coefs, null, ar1, series, time)
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, n_sim)
    args = (model, test, term, unit, exchange, time, B, simulate)
    if n_jobs == 1:
        out = [_one(*args, s) for s in seeds]
    else:
        from joblib import Parallel, delayed

        n = os.cpu_count() if n_jobs in (-1, None) else n_jobs
        out = Parallel(n_jobs=n)(delayed(_one)(*args, s) for s in seeds)
    p_perm = np.array([o[0] for o in out])
    p_wald = np.array([o[1] for o in out])
    ok = p_perm[~np.isnan(p_perm)]
    unif = st.kstest(ok, "uniform").pvalue if len(ok) > 1 else np.nan
    return CalibrationResult(
        rejection=_rejection({"Permutation": p_perm, "Wald": p_wald}, alpha),
        p_perm=p_perm, p_wald=p_wald, B_used=np.array([o[2] for o in out]),
        uniformity=float(unif), alpha=alpha, term=term, method=test.method,
        null=null, n_sim=n_sim, B=B)
