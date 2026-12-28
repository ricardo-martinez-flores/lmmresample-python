"""Bootstrap confidence intervals for the fixed effects of mixed models."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as st

from .lmm import LMMResult, fit_design, join_columns, lmer


# ----------------------------------------------------------------- helpers
def _quantile(x, probs):
    """Quantiles of type 6 (R), i.e. the Weibull plotting positions."""
    return np.quantile(x, probs, method="weibull")


def expanded_probs(n_clusters: int, alpha: float, n_strata: int = 1) -> np.ndarray:
    df = n_clusters - n_strata
    if df < 1:
        return np.array([alpha, 1 - alpha])
    z = np.sqrt(n_clusters / df) * st.t.ppf(1 - alpha, df)
    return st.norm.cdf([-z, z])


def bca_limits(boot, est, jack, alpha):
    jack = jack[~np.isnan(jack)]
    p_below = np.mean(boot < est) + 0.5 * np.mean(boot == est)
    if p_below <= 0 or p_below >= 1:
        warnings.warn("BCa bias correction is undefined; returning percentile "
                      "limits.", stacklevel=3)
        return _quantile(boot, [alpha, 1 - alpha])
    z0 = st.norm.ppf(p_below)
    d = jack.mean() - jack
    acc = np.sum(d**3) / (6 * np.sum(d**2) ** 1.5)
    if not np.isfinite(acc):
        acc = 0.0
    z = st.norm.ppf([alpha, 1 - alpha])
    adj = st.norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
    return _quantile(boot, adj)


def _nested_grouping(model: LMMResult, data: pd.DataFrame, cluster: str) -> list[str]:
    nested: list[str] = []
    cl = data[cluster].astype(str)
    for b in model.design.blocks:
        vars_ = [v for v in b.term.group.split(":") if v in data.columns]
        if cluster in vars_ or not vars_:
            continue
        g = join_columns(data, vars_)
        if (cl.groupby(g.to_numpy()).nunique() == 1).all():
            nested += [v for v in vars_ if v not in nested]
        else:
            warnings.warn(
                f"Random effects grouped by `{b.term.group}` are crossed with "
                f"`{cluster}`; bootstrap intervals reflect sampling of "
                f"`{cluster}` only.", stacklevel=3)
    return nested


def _default_terms(model: LMMResult, exclude: list[str]) -> list[str]:
    spec = model.design.fixed_spec
    keep = []
    for t in spec.terms:
        factors = {str(f) for f in t.factors if str(f) != "1"}
        if not factors or factors & set(exclude):
            continue
        keep += [model.design.x_names[i] for i in spec.term_indices[t]]
    if not keep:
        raise ValueError("No fixed-effect coefficients to report; choose them "
                         "with `terms`.")
    return keep


def _strata(data, cluster, strata):
    if strata is None:
        return None
    if strata not in data.columns:
        raise KeyError(f"Column `{strata}` not found in the data.")
    cl = data[cluster].astype(str)
    s = data[strata].astype(str)
    if (s.groupby(cl).nunique() > 1).any():
        raise ValueError(f"`{strata}` must be constant within each `{cluster}`.")
    ids = pd.unique(cl)
    first = s.groupby(cl).first()
    stratum_of = first.loc[ids].to_numpy()
    if (pd.Series(stratum_of).value_counts() < 2).any():
        raise ValueError("Every stratum needs at least 2 clusters.")
    return stratum_of


class _CaseResampler:
    def __init__(self, data, cluster, nested, stratum_of=None):
        cl = data[cluster].astype(str).to_numpy()
        self.ids = pd.unique(cl)
        codes = pd.Index(self.ids).get_indexer(cl)
        order = np.argsort(codes, kind="stable")
        bounds = np.searchsorted(codes[order], np.arange(len(self.ids) + 1))
        self.rows_of = [order[bounds[i]:bounds[i + 1]] for i in range(len(self.ids))]
        if stratum_of is None:
            self.groups = [np.arange(len(self.ids))]
        else:
            self.groups = [np.flatnonzero(stratum_of == s) for s in pd.unique(stratum_of)]
        self.data, self.cluster, self.nested = data, cluster, nested

    def draw(self, B, rng):
        out = np.zeros((len(self.ids), B), dtype=int)
        for g in self.groups:
            out[g, :] = g[rng.integers(0, len(g), size=(len(g), B))]
        return out

    def build(self, draws, b):
        pick = draws[:, b]
        rows = np.concatenate([self.rows_of[i] for i in pick])
        copy = np.repeat(np.arange(len(pick)), [len(self.rows_of[i]) for i in pick])
        newdata = self.data.iloc[rows].reset_index(drop=True)
        suffix = pd.Series(copy + 1).astype(str)
        for v in [self.cluster] + self.nested:
            newdata[v] = newdata[v].astype(str) + "#" + suffix
        return newdata


class _WildResampler:
    def __init__(self, model: LMMResult, data, cluster):
        self.xb = model.predict(include_random=False)
        self.e = model.y - self.xb
        cl = data[cluster].astype(str).to_numpy()
        self.cl = pd.Index(pd.unique(cl)).get_indexer(cl)
        self.n_cl = self.cl.max() + 1

    def draw(self, B, rng):
        return rng.choice(np.array([-1, 1]), size=(self.n_cl, B))

    def response(self, draws, b):
        return self.xb + draws[self.cl, b] * self.e


def _statfun_values(statfun, fit):
    """Values of a user statistic: (names or None, values)."""
    v = statfun(fit)
    if isinstance(v, dict):
        v = pd.Series(v)
    if isinstance(v, pd.Series):
        return [str(k) for k in v.index], v.to_numpy(dtype=float)
    arr = np.atleast_1d(np.asarray(v, dtype=float))
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("`statfun` must return a number or a 1-D set of numbers.")
    return None, arr


def _estimates(fit, terms, statfun=None):
    if fit is None:
        return np.full(len(terms), np.nan)
    if statfun is not None:
        try:
            _, v = _statfun_values(statfun, fit)
        except Exception:  # noqa: BLE001
            return np.full(len(terms), np.nan)
        return v if len(v) == len(terms) else np.full(len(terms), np.nan)
    idx = [fit.design.x_names.index(t) for t in terms]
    return fit.beta[idx]


def _boot_chunk(model, resampler, kind, draws, idx, terms, statfun=None):
    out = np.full((len(idx), len(terms)), np.nan)
    status = []
    for i, b in enumerate(idx):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if kind == "case":
                    fit = lmer(model.formula, resampler.build(draws, b),
                               reml=model.reml, start=model.theta)
                else:
                    y = resampler.response(draws, b)
                    fit = fit_design(model.design, y, reml=model.reml,
                                     start=model.theta, warn=False)
                    if statfun is not None:  # the refit with its data
                        fit.data = model.data.assign(
                            **{model.design.parsed.response: y})
            out[i] = _estimates(fit, terms, statfun)
            status.append("ok" if fit.converged else "nonconverged")
        except Exception:  # noqa: BLE001
            status.append("failed")
    return out, status


def _run(model, resampler, kind, draws, idx, terms, n_jobs, statfun=None):
    idx = np.asarray(idx)
    if n_jobs == 1 or len(idx) < 2:
        return _boot_chunk(model, resampler, kind, draws, idx, terms, statfun)
    from joblib import Parallel, delayed

    n = os.cpu_count() if n_jobs in (-1, None) else n_jobs
    chunks = [c for c in np.array_split(idx, 4 * n) if len(c)]
    res = Parallel(n_jobs=n)(delayed(_boot_chunk)(model, resampler, kind, draws, c, terms,
                                                  statfun)
                             for c in chunks)
    return np.vstack([r[0] for r in res]), [s for r in res for s in r[1]]


def _jackknife(model, data, cluster, terms, n_jobs=1, statfun=None):
    ids = pd.unique(data[cluster].astype(str))
    if len(ids) < 3:
        raise ValueError(f"At least 3 levels of `{cluster}` are needed.")

    def one(i):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit = lmer(model.formula, data[data[cluster].astype(str) != i],
                           reml=model.reml, start=model.theta)
                return _estimates(fit, terms, statfun)
            except Exception:  # noqa: BLE001
                return np.full(len(terms), np.nan)

    return np.vstack([one(i) for i in ids])


def mc_error(boot: np.ndarray, terms, probs) -> pd.DataFrame:
    """Monte Carlo standard error of each interval limit (distribution-free,
    from the order statistics around the limit)."""
    rows = []
    for j, t in enumerate(terms):
        b = np.sort(boot[:, j][~np.isnan(boot[:, j])])
        n = len(b)
        if probs is None or n < 10:
            rows.append(dict(term=t, mc_se_low=np.nan, mc_se_high=np.nan, relative=np.nan))
            continue
        se = []
        for q in probs:
            half = np.sqrt(n * q * (1 - q))
            lo = max(1, int(np.floor(n * q - half)))
            hi = min(n, int(np.ceil(n * q + half)))
            se.append((b[hi - 1] - b[lo - 1]) / 2)
        lim = _quantile(b, probs)
        width = abs(lim[1] - lim[0])
        rows.append(dict(term=t, mc_se_low=se[0], mc_se_high=se[1],
                         relative=max(se) / width if width > 0 else np.nan))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ results
@dataclass
class BootResult:
    intervals: pd.DataFrame
    boot: np.ndarray = field(repr=False)
    estimate: pd.Series = field(repr=False)
    jackknife: np.ndarray | None = field(repr=False, default=None)
    mc_error: pd.DataFrame | None = field(repr=False, default=None)
    resample: str = ""
    ci: str = ""
    level: float = 0.95
    cluster: str = ""
    n_clusters: int = 0
    n_strata: int = 1
    B: int = 0
    B_used: int = 0
    B_run: int = 0
    mc_tol: float | None = None
    seed: int | None = None

    def confint(self, ci: str | None = None, level: float | None = None) -> pd.DataFrame:
        return _intervals(self, ci or self.ci, level or self.level)

    def __repr__(self) -> str:
        lab = {"expanded": "expanded percentile", "percentile": "percentile",
               "basic": "basic", "bca": "BCa"}[self.ci]
        res = {"case": "case bootstrap of", "wild": "wild bootstrap by"}[self.resample]
        tab = self.intervals[["term", "estimate", "conf_low", "conf_high"]].copy()
        lines = [f"Bootstrap {int(self.level * 100)}% confidence intervals ({lab})", "",
                 f"Resampling: {res} `{self.cluster}` ({self.n_clusters} clusters)", "",
                 tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"), "",
                 f"Replicates: {self.B_used} of {self.B_run} used"
                 + (f" (stopped at Monte Carlo error <= {100 * self.mc_tol:g}% of the "
                    f"interval width; maximum {self.B})" if self.B_run < self.B else "")]
        if self.mc_error is not None and np.isfinite(self.mc_error["relative"]).any():
            lines.append(f"Monte Carlo error of the limits: up to "
                         f"{100 * np.nanmax(self.mc_error['relative']):.1f}% of the "
                         "interval width")
        return "\n".join(lines)


def _probs(res, ci, level):
    alpha = (1 - level) / 2
    if ci == "expanded":
        return expanded_probs(res.n_clusters, alpha, res.n_strata)
    if ci in ("percentile", "basic"):
        return np.array([alpha, 1 - alpha])
    return None


def _intervals(res: BootResult, ci: str, level: float) -> pd.DataFrame:
    alpha = (1 - level) / 2
    rows = []
    for j, t in enumerate(res.estimate.index):
        b = res.boot[:, j]
        b = b[~np.isnan(b)]
        est = res.estimate[t]
        if ci == "expanded":
            lim = _quantile(b, expanded_probs(res.n_clusters, alpha, res.n_strata))
        elif ci == "percentile":
            lim = _quantile(b, [alpha, 1 - alpha])
        elif ci == "basic":
            lim = 2 * est - _quantile(b, [1 - alpha, alpha])
        else:
            if res.jackknife is None:
                raise ValueError("BCa intervals need the jackknife; run boot_ci "
                                 "with ci='bca'.")
            lim = bca_limits(b, est, res.jackknife[:, j], alpha)
        rows.append(dict(term=t, estimate=est, conf_low=lim[0], conf_high=lim[1],
                         type=ci, level=level))
    return pd.DataFrame(rows)


def boot_ci(
    model: LMMResult,
    cluster: str,
    resample: str = "case",
    ci: str = "expanded",
    level: float = 0.95,
    strata: str | None = None,
    terms: list[str] | None = None,
    B: int = 4999,
    seed: int | None = None,
    mc_tol: float | None = None,
    statfun=None,
    n_jobs: int = 1,
    draws: np.ndarray | None = None,
) -> BootResult:
    """Cluster bootstrap confidence intervals for fixed effects.

    Parameters mirror ``boot_ci()`` in the R package.

    ``statfun`` (optional) gives intervals for any quantity computed from
    the fitted model instead of its coefficients, such as the latency or
    onset of an effect read from the predicted curves: a function taking a
    fitted model (:class:`LMMResult`) and returning a number, or several as
    a dict, a :class:`pandas.Series` (named) or an array. It is applied to
    the model and to every bootstrap refit, which carries its data
    (``fit.data``), so ``fit.predict()`` and the data columns can be used.
    Refits for which it fails are excluded. Statistics that change in steps,
    such as an onset read from a time grid, are better served by the
    percentile or expanded intervals than by BCa. With ``n_jobs > 1``,
    define it at module level (with :func:`functools.partial` for extra
    arguments) rather than as a lambda typed in an interactive session.

    ``draws`` (advanced)
    gives the resamples as a matrix with one column per replicate: indices
    of the clusters drawn (case) or their signs (wild), 0-based, clusters in
    order of first appearance.
    """
    if resample not in ("case", "wild"):
        raise ValueError("`resample` must be 'case' or 'wild'.")
    if ci not in ("expanded", "percentile", "bca", "basic"):
        raise ValueError("`ci` must be 'expanded', 'percentile', 'bca' or 'basic'.")
    if not 0 < level < 1:
        raise ValueError("`level` must be between 0 and 1.")
    if mc_tol is not None and ci == "bca":
        raise ValueError("`mc_tol` is not available for BCa intervals.")
    data = model.data
    if cluster not in data.columns:
        raise KeyError(f"Column `{cluster}` not found in the data.")
    n_clusters = data[cluster].nunique()
    if n_clusters < 3:
        raise ValueError(f"At least 3 clusters are needed; found {n_clusters}.")
    stratum_of = _strata(data, cluster, strata)
    n_strata = 1 if stratum_of is None or resample == "wild" else len(set(stratum_of))
    nested = _nested_grouping(model, data, cluster)
    if statfun is not None:
        if not callable(statfun):
            raise ValueError("`statfun` must be a function of a fitted model.")
        if terms is not None:
            raise ValueError("`terms` and `statfun` are mutually exclusive.")
        try:
            names, values = _statfun_values(statfun, model)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"`statfun` failed on the fitted model: {e}") from e
        if np.isnan(values).any():
            raise ValueError("`statfun` returned NaN for the fitted model.")
        if names is None:
            from .perm import _statfun_label
            lab = _statfun_label(statfun)
            names = [lab] if len(values) == 1 else [f"{lab}[{i}]" for i in range(len(values))]
        terms = names
    elif terms is None:
        terms = _default_terms(model, [cluster] + nested)
    missing = ([] if statfun is not None else
               [t for t in terms if t not in model.design.x_names])
    if missing:
        raise ValueError(f"{missing} are not fixed-effect coefficients; available: "
                         f"{model.design.x_names}.")
    resampler = (_CaseResampler(data, cluster, nested, stratum_of) if resample == "case"
                 else _WildResampler(model, data, cluster))
    draws = resampler.draw(B, np.random.default_rng(seed)) if draws is None else np.asarray(draws)
    B = draws.shape[1]
    est = pd.Series(_estimates(model, terms, statfun), index=terms)
    jack = _jackknife(model, data, cluster, terms, statfun=statfun) if ci == "bca" else None
    res = BootResult(intervals=pd.DataFrame(), boot=np.empty((0, len(terms))),
                     estimate=est, jackknife=jack, resample=resample, ci=ci,
                     level=level, cluster=cluster, n_clusters=n_clusters,
                     n_strata=n_strata, B=B, mc_tol=mc_tol, seed=seed)
    if mc_tol is None:
        boot, status = _run(model, resampler, resample, draws, range(B), terms, n_jobs,
                            statfun)
    else:
        boot, status, done = np.empty((0, len(terms))), [], 0
        while done < B:
            size = min(B, 1000) if done == 0 else 500
            idx = range(done, min(B, done + size))
            bb, ss = _run(model, resampler, resample, draws, idx, terms, n_jobs, statfun)
            boot, status, done = np.vstack([boot, bb]), status + ss, idx[-1] + 1
            res.boot = boot
            mc = mc_error(boot, terms, _probs(res, ci, level))
            if done >= B or (mc["relative"].dropna() <= mc_tol).all():
                break
    ok = np.array([s == "ok" for s in status])
    boot = np.where(ok[:, None], boot, np.nan)
    used = ~np.isnan(boot).any(axis=1)
    if (~used).sum() / len(used) > 0.05:
        why = ("failed, did not converge or gave no value of `statfun`"
               if statfun is not None else "failed or did not converge")
        warnings.warn(f"{(~used).sum()} of {len(used)} bootstrap refits {why} and "
                      "were excluded.", stacklevel=2)
    res.boot = boot
    res.B_run = len(used)
    res.B_used = int(used.sum())
    res.intervals = _intervals(res, ci, level)
    res.mc_error = mc_error(boot, terms, _probs(res, ci, level))
    return res
