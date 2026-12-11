"""Diagnostics: residual autocorrelation within series, misfit of the time
course, influence of each cluster, and agreement with cluster means."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as st

from .lmm import LMMResult, lmer


# ----------------------------------------------------------- autocorrelation
def _correct_ar1(acf_obs: np.ndarray, lengths: np.ndarray, n_rep: int = 4000,
                 seed: int = 20261003) -> float:
    """AR(1) coefficient whose expected per-series sample ACF (biased
    downwards in short series) matches the observed mean ACF."""
    acf_obs = acf_obs[~np.isnan(acf_obs)]
    if len(acf_obs) == 0:
        return np.nan
    L = len(acf_obs)
    grid = np.concatenate([np.arange(-0.95, 0.99 + 1e-9, 0.01),
                           np.arange(0.991, 0.999 + 1e-9, 0.001)])
    lengths = np.minimum(lengths, 500)
    rng = np.random.default_rng(seed)
    lens = rng.choice(lengths, n_rep, replace=False) if len(lengths) > n_rep \
        else np.resize(lengths, n_rep)
    zs = {n: rng.standard_normal((n, int(np.sum(lens == n)))) for n in np.unique(lens)}
    expected = np.empty((L, len(grid)))
    for gi, phi in enumerate(grid):
        innov = np.sqrt(1 - phi**2)
        acfs = []
        for n, z in zs.items():
            x = z.copy()
            for t in range(1, n):
                x[t] = phi * x[t - 1] + innov * z[t]
            x = x - x.mean(axis=0)
            den = np.sum(x**2, axis=0)
            a = np.full((x.shape[1], L), np.nan)
            for k in range(1, L + 1):
                if k < n:
                    a[:, k - 1] = np.sum(x[k:] * x[:-k], axis=0) / den
            acfs.append(a)
        expected[:, gi] = np.nanmean(np.vstack(acfs), axis=0)
    loss = np.sum((expected - acf_obs[:, None]) ** 2, axis=0)
    j = int(np.argmin(loss))
    if j == 0 or j == len(grid) - 1:
        return float(grid[j])
    x, y = grid[j - 1:j + 2], loss[j - 1:j + 2]
    den = (x[0] - x[1]) * (x[0] - x[2]) * (x[1] - x[2])
    a = (x[2] * (y[1] - y[0]) + x[1] * (y[0] - y[2]) + x[0] * (y[2] - y[1])) / den
    b = (x[2]**2 * (y[0] - y[1]) + x[1]**2 * (y[2] - y[0]) + x[0]**2 * (y[1] - y[2])) / den
    if a <= 0:
        return float(grid[j])
    return float(min(max(-b / (2 * a), x[0]), x[2]))


@dataclass
class AcfResult:
    acf: pd.DataFrame
    phi: float
    phi_raw: float
    corrected: bool
    n_series: int
    n_skipped: int
    median_length: float

    def __repr__(self) -> str:
        return (f"Residual autocorrelation within series ({self.n_series} series, "
                f"median length {self.median_length:g})\n\n"
                f"AR(1) coefficient: {self.phi:.3f}"
                + (f" (corrected for short-series bias; raw lag-1 mean {self.phi_raw:.3f})"
                   if self.corrected else "")
                + "\n\n" + self.acf.round(3).to_string(index=False))


def diag_acf(model: LMMResult, series: str, time: str, lag_max: int | None = None,
             correct: bool = True) -> AcfResult:
    """Mean autocorrelation of the residuals within series (e.g. trials), and
    the AR(1) coefficient that best matches it."""
    data = model.data
    for c in (series, time):
        if c not in data.columns:
            raise KeyError(f"Column `{c}` not found in the data.")
    r = model.residuals()
    order = np.lexsort((data[time].to_numpy(), data[series].astype(str).to_numpy()))
    s = data[series].astype(str).to_numpy()[order]
    groups = [g for _, g in pd.Series(r[order]).groupby(s, sort=False)]
    lengths = np.array([len(g) for g in groups])
    if lag_max is None:
        lag_max = max(1, min(20, int(lengths.min()) - 2))
    usable = [g.to_numpy() for g in groups if len(g) >= lag_max + 2]
    if not usable:
        raise ValueError(f"No series has at least {lag_max + 2} samples; reduce `lag_max`.")
    acfs = np.full((len(usable), lag_max), np.nan)
    for i, x in enumerate(usable):
        x = x - x.mean()
        den = np.sum(x**2)
        if den == 0:
            continue
        for k in range(1, lag_max + 1):
            acfs[i, k - 1] = np.sum(x[k:] * x[:-k]) / den
    tab = pd.DataFrame(dict(lag=np.arange(1, lag_max + 1),
                            acf=np.nanmean(acfs, axis=0),
                            lower=np.nanquantile(acfs, 0.1, axis=0),
                            upper=np.nanquantile(acfs, 0.9, axis=0)))
    phi_raw = float(tab["acf"].iloc[0])
    phi = _correct_ar1(tab["acf"].to_numpy(), np.array([len(u) for u in usable])) \
        if correct else phi_raw
    return AcfResult(acf=tab, phi=phi, phi_raw=phi_raw, corrected=correct,
                     n_series=len(usable), n_skipped=len(groups) - len(usable),
                     median_length=float(np.median(lengths)))


# --------------------------------------------------------------- time course
@dataclass
class TimecourseResult:
    timecourse: pd.DataFrame
    residual_sd: float
    max_abs: pd.Series
    max_z: pd.Series
    threshold: float

    @property
    def misfit(self) -> bool:
        return bool((self.max_z > self.threshold).any())

    def __repr__(self) -> str:
        lines = ["Mean residual over time", ""]
        for g in self.max_z.index:
            lines.append(f"  {g}: max |mean residual| = {self.max_abs[g]:.2f} SD; "
                         f"max |z| = {self.max_z[g]:.2f}")
        lines.append(f"\nBonferroni threshold |z| = {self.threshold:.2f}: "
                     + ("MISFIT" if self.misfit else "no systematic misfit"))
        return "\n".join(lines)


def diag_timecourse(model: LMMResult, time: str, by: str | None = None,
                    cluster: str | None = None, bins: int | None = 30) -> TimecourseResult:
    """Mean residual over time (by condition), averaged within clusters first;
    a systematic pattern shows that the time course is misfitted."""
    data = model.data
    r = model.residuals()
    t = data[time].to_numpy(dtype=float)
    if bins is not None and len(np.unique(t)) > 50:
        breaks = np.linspace(t.min(), t.max(), bins + 1)
        mids = (breaks[1:] + breaks[:-1]) / 2
        idx = np.clip(np.searchsorted(breaks, t, side="right") - 1, 0, bins - 1)
        t = mids[idx]
    grp = np.full(len(r), "all") if by is None else data[by].astype(str).to_numpy()
    cl = np.arange(len(r)).astype(str) if cluster is None else data[cluster].astype(str).to_numpy()
    df = pd.DataFrame(dict(r=r, cl=cl, grp=grp, t=t))
    per = df.groupby(["cl", "grp", "t"], sort=False)["r"].mean().reset_index()
    summ = per.groupby(["grp", "t"]).agg(mean=("r", "mean"), sd=("r", "std"), n=("r", "size")).reset_index()
    summ["se"] = np.where(summ["n"] > 1, summ["sd"] / np.sqrt(summ["n"]), np.nan)
    summ = summ.rename(columns={"grp": "group", "t": "time"}).drop(columns="sd")
    summ["z"] = summ["mean"] / summ["se"]
    sd_r = float(np.std(r, ddof=1))
    ok = np.isfinite(summ["z"])
    return TimecourseResult(
        timecourse=summ[["group", "time", "mean", "se", "n", "z"]],
        residual_sd=sd_r,
        max_abs=summ.groupby("group")["mean"].apply(lambda m: np.max(np.abs(m))) / sd_r,
        max_z=summ[ok].groupby("group")["z"].apply(lambda z: np.max(np.abs(z))),
        threshold=float(st.norm.ppf(1 - 0.025 / max(1, ok.sum()))),
    )


# ------------------------------------------------------------------ influence
@dataclass
class LosoResult:
    estimates: pd.DataFrame
    full: pd.Series
    se: pd.Series
    change: pd.DataFrame = field(repr=False)
    std_change: pd.DataFrame = field(repr=False)
    cluster: str = ""

    def __repr__(self) -> str:
        worst = self.std_change.abs().max()
        who = self.std_change.abs().idxmax()
        tab = pd.DataFrame(dict(estimate=self.full, se=self.se,
                                max_std_change=worst, cluster=who))
        return (f"Leave-one-`{self.cluster}`-out influence ({len(self.estimates)} refits)\n\n"
                + tab.round(3).to_string())


def diag_loso(model: LMMResult, cluster: str, terms: list[str] | None = None) -> LosoResult:
    """Refit the model leaving out each cluster in turn: change of each
    fixed effect, also in standard errors of the full fit."""
    from .boot import _default_terms, _estimates

    data = model.data
    if terms is None:
        terms = _default_terms(model, [cluster])
    ids = pd.unique(data[cluster].astype(str))
    rows = []
    for i in ids:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                f = lmer(model.formula, data[data[cluster].astype(str) != i],
                         reml=model.reml, start=model.theta)
                rows.append(_estimates(f, terms))
            except Exception:  # noqa: BLE001
                rows.append(np.full(len(terms), np.nan))
    est = pd.DataFrame(rows, index=ids, columns=terms)
    full = model.fixef[terms]
    se = model.se[terms]
    change = est - full
    return LosoResult(estimates=est, full=full, se=se, change=change,
                      std_change=change / se, cluster=cluster)


@dataclass
class AgreementResult:
    estimate: float
    mean_diff: float
    se_diff: float
    discrepancy: float
    relative: float
    flagged: bool
    tolerance: float
    diffs: pd.Series = field(repr=False)

    def __repr__(self) -> str:
        return (f"Model estimate {self.estimate:.3f} vs mean of cluster differences "
                f"{self.mean_diff:.3f} (SE {self.se_diff:.3f}); discrepancy "
                f"{self.discrepancy:+.3f} ({100 * self.relative:+.0f}%)"
                + ("  FLAGGED" if self.flagged else ""))


def diag_agreement(model: LMMResult, term: str, cluster: str,
                   tolerance: float = 0.25) -> AgreementResult:
    """Compare the model's two-level effect with the mean of per-cluster
    differences of raw means; a large discrepancy flags a model whose
    estimate does not reflect the data."""
    data = model.data
    vals = data[term]
    lev = (list(vals.cat.remove_unused_categories().cat.categories)
           if isinstance(vals.dtype, pd.CategoricalDtype) else sorted(vals.astype(str).unique()))
    lev = [str(x) for x in lev]
    if len(lev) != 2:
        raise ValueError(f"`{term}` must have exactly two levels.")
    y = data[model.design.parsed.response]
    means = y.groupby([data[cluster].astype(str), vals.astype(str)]).mean().unstack()
    diffs = (means[lev[1]] - means[lev[0]]).dropna()
    if len(diffs) < 2:
        raise ValueError("Fewer than two clusters have both levels.")
    md, sd = float(diffs.mean()), float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
    coefs = [c for c in model.design.x_names if c.startswith(f"{term}[")]
    if len(coefs) != 1:
        raise ValueError(f"'{term}' must be a two-level factor main effect in the model.")
    # The coded difference between the two levels in the model matrix
    X = model.design.X[:, model.design.x_names.index(coefs[0])]
    v = vals.astype(str).to_numpy()
    coded = X[v == lev[1]].mean() - X[v == lev[0]].mean()
    est = float(model.fixef[coefs[0]] * coded)
    disc = est - md
    rel = disc / abs(md) if md != 0 else np.inf
    return AgreementResult(estimate=est, mean_diff=md, se_diff=sd, discrepancy=disc,
                           relative=rel, flagged=bool(abs(rel) > tolerance and abs(disc) > sd),
                           tolerance=tolerance, diffs=diffs)
