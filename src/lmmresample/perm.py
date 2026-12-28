"""Permutation tests for terms of linear mixed models."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .engines import FreedmanLaneEngine, RelabelEngine
from .exchange import Exchange
from .lmm import LMMResult
from .terms import centred_vars, relabel_variable, term_info


class ConfoundingWarning(UserWarning):
    """The relabelled variable is correlated with another unit-level variable."""


# ------------------------------------------------------------------ statistics
def statistic(fit: LMMResult | None, coefs: list[str], type_: str,
              statfun=None) -> float:
    if fit is None:
        return np.nan
    try:
        if type_ == "custom":
            return float(statfun(fit))
        if type_ == "chi2":
            return fit.wald_chi2(coefs)
        i = fit.design.x_names.index(coefs[0])
        return float(fit.beta[i] / np.sqrt(fit.vcov_beta[i, i]))
    except Exception:  # noqa: BLE001
        return np.nan


def perm_pvalue(observed: float, null: np.ndarray, alternative: str) -> float:
    null = null[~np.isnan(null)]
    if len(null) == 0:
        return np.nan
    tol = 1e-8 * max(1.0, abs(observed))
    if alternative == "two-sided":
        b = np.sum(np.abs(null) >= abs(observed) - tol)
    elif alternative == "greater":
        b = np.sum(null >= observed - tol)
    else:
        b = np.sum(null <= observed + tol)
    return (b + 1) / (len(null) + 1)


def _is_extreme(observed, null, alternative):
    tol = 1e-8 * max(1.0, abs(observed))
    with np.errstate(invalid="ignore"):
        if alternative == "two-sided":
            out = np.abs(null) >= abs(observed) - tol
        elif alternative == "greater":
            out = null >= observed - tol
        else:
            out = null <= observed + tol
    return out & ~np.isnan(null)


# -------------------------------------------------------------- test settings
@dataclass
class ResolvedTest:
    method: str
    variable: str | None
    coefs: list[str]
    type: str


def resolve_test(model, term, coef, method, variable=None, unit=None,
                 covariates=None) -> ResolvedTest:
    info = term_info(model, term)
    if method == "auto":
        simple = info.is_column and not info.in_interaction and coef is None \
            and len(info.coefs) == 1
        if variable is not None or covariates is not None:
            method = "relabel"
        elif simple or (info.is_column and not info.in_interaction and coef is not None):
            method = "relabel"
        else:
            method = "freedman-lane"
    if covariates is not None and method != "relabel":
        raise ValueError("`covariates` is used with method='relabel'; "
                         "Freedman-Lane already adjusts for the other terms.")
    if info.in_interaction and not centred_vars(model, info.others):
        msg = (f"'{term}' is contained in a higher-order term ({info.higher}). "
               "Test the highest-order interaction first, or code every "
               "variable it interacts with as numeric and centred (mean zero), "
               "e.g. a centred spline basis from centred_ns() or a two-level "
               "condition coded -0.5/0.5; it is then the effect at the mean of "
               "those variables.")
        raise ValueError(msg)
    if coef is None:
        coefs = info.coefs
    else:
        coefs = [coef] if isinstance(coef, str) else list(coef)
        bad = [c for c in coefs if c not in info.coefs]
        if bad:
            raise ValueError(f"{bad} not coefficients of '{term}'; available: "
                             f"{info.coefs}.")
    if method == "relabel":
        variable = relabel_variable(model, term, variable, unit)
    return ResolvedTest(method=method, variable=variable, coefs=coefs,
                        type="chi2" if len(coefs) > 1 else "t")


# ---------------------------------------------------------- Smith procedure
def _covariate_names(covariates) -> list[str]:
    if isinstance(covariates, str):
        return [c.strip() for c in covariates.replace("~", "").split("+") if c.strip()]
    return list(covariates)


def smith_adjust(model: LMMResult, variable: str, covariates, unit: str):
    """Replace ``variable`` by its residual on unit-level covariates and refit
    (Smith procedure; Winkler et al., 2014)."""
    covs = _covariate_names(covariates)
    data = model.data
    if variable in covs:
        raise ValueError(f"`{variable}` cannot be one of its own covariates.")
    missing = [c for c in covs + [unit] if c not in data.columns]
    if missing:
        raise KeyError(f"Column(s) {missing} not found in the data.")
    fixed_vars = set().union(*[set(t.split(":")) for t in
                               (str(x) for x in model.design.fixed_spec.terms)])
    absent = [c for c in covs if c not in fixed_vars]
    if absent:
        raise ValueError(f"Covariate(s) {absent} are not in the fixed effects of "
                         "the model; the Smith procedure adjusts for covariates "
                         "that are in the model.")
    if not pd.api.types.is_numeric_dtype(data[variable]):
        raise ValueError(f"`covariates` requires a numeric `{variable}`.")
    g = data[unit].astype(str)
    for v in [variable] + covs:
        if (data[v].astype(str).groupby(g).nunique() > 1).any():
            raise ValueError(f"`{v}` must be constant within each `{unit}`.")
    first = data.groupby(g, sort=True).head(1)
    first = first.set_index(first[unit].astype(str)).sort_index()
    Xc = pd.get_dummies(first[covs], drop_first=True).astype(float).to_numpy()
    Xc = np.column_stack([np.ones(len(first)), Xc])
    yv = first[variable].to_numpy(dtype=float)
    coef, *_ = np.linalg.lstsq(Xc, yv, rcond=None)
    r = yv - Xc @ coef
    r = r - r.mean()
    newdata = data.copy()
    newdata[variable] = pd.Series(r, index=first.index).loc[g].to_numpy()
    new_model = model.refit_data(newdata)
    return new_model


def check_unit_confounds(model: LMMResult, variable: str, unit: str) -> None:
    data = model.data
    if unit not in data.columns or not pd.api.types.is_numeric_dtype(data[variable]):
        return
    g = data[unit].astype(str)
    first = data.groupby(g, sort=False).head(1)
    x = first[variable].to_numpy(dtype=float)
    if np.std(x) == 0:
        return
    names = set().union(*[set(str(t).split(":")) for t in model.design.fixed_spec.terms])
    flagged = []
    for v in sorted(names - {variable, unit, "1"}):
        if v not in data.columns or not pd.api.types.is_numeric_dtype(data[v]):
            continue
        if (data[v].groupby(g).nunique() > 1).any():
            continue
        z = first[v].to_numpy(dtype=float)
        if np.std(z) > 0 and abs(np.corrcoef(x, z)[0, 1]) >= 0.2:
            flagged.append(v)
    if flagged:
        warnings.warn(
            f"`{variable}` is correlated with {flagged} across units; "
            f"relabelling `{variable}` alone also breaks that correlation. If "
            f"they are covariates, pass covariates={' + '.join(flagged)!r} "
            "(Smith procedure).", ConfoundingWarning, stacklevel=3)


# ---------------------------------------------------------------- execution
def _statfun_label(statfun) -> str:
    f = getattr(statfun, "func", statfun)  # functools.partial
    name = getattr(f, "__name__", "statfun")
    return "statfun" if name == "<lambda>" else name


def _check_statfun(statfun, coef):
    if statfun is None:
        return
    if not callable(statfun):
        raise ValueError("`statfun` must be a function of a fitted model "
                         "returning a number.")
    if coef is not None:
        raise ValueError("`coef` and `statfun` are mutually exclusive.")


def _refit_chunk(engine, draws, idx, coefs, type_, statfun=None):
    out = np.full(len(idx), np.nan)
    status = []
    for j, b in enumerate(idx):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = engine.refit(draws, b, with_data=statfun is not None)
            out[j] = statistic(fit, coefs, type_, statfun)
            status.append("ok" if fit.converged else "nonconverged")
        except Exception:  # noqa: BLE001
            status.append("failed")
    return out, status


def run_refits(engine, draws, idx, coefs, type_, n_jobs=1, statfun=None):
    idx = np.asarray(idx)
    if n_jobs == 1 or len(idx) < 2:
        return _refit_chunk(engine, draws, idx, coefs, type_, statfun)
    from joblib import Parallel, delayed

    n = os.cpu_count() if n_jobs in (-1, None) else n_jobs
    chunks = [c for c in np.array_split(idx, max(1, 4 * n)) if len(c)]
    res = Parallel(n_jobs=n)(
        delayed(_refit_chunk)(engine, draws, c, coefs, type_, statfun) for c in chunks
    )
    stats = np.concatenate([r[0] for r in res])
    status = [s for r in res for s in r[1]]
    return stats, status


# ------------------------------------------------------------------ results
@dataclass
class PermResult:
    term: str
    coefs: list[str]
    method: str
    variable: str | None
    covariates: list[str] | None
    statistic: float
    stat_type: str
    df: int
    p_value: float
    alternative: str
    null: np.ndarray = field(repr=False)
    status: list[str] = field(repr=False)
    unit: str = ""
    exchange: Exchange | None = None
    n_units: int = 0
    n_blocks: int = 0
    B: int = 0
    B_used: int = 0
    B_run: int = 0
    sequential: int | None = None
    stopped_early: bool = False
    seed: int | None = None

    def __repr__(self) -> str:
        name = {"chi2": "chi2", "custom": self.coefs[0]}.get(self.stat_type, "t")
        lines = [f"Permutation test for `{self.term}`"
                 + (f" (custom statistic `{self.coefs[0]}`)" if self.stat_type == "custom"
                    else f" ({len(self.coefs)} coefficients)" if len(self.coefs) > 1
                    else ""),
                 "",
                 f"Method:    {'Relabelling' if self.method == 'relabel' else 'Freedman-Lane residual permutation'}"]
        if self.method == "relabel" and self.variable and self.variable != self.term:
            lines.append(f"Relabels:  `{self.variable}` (null: no effect of "
                         f"`{self.variable}` in any term)")
        if self.covariates:
            lines.append(f"Covariates: {' + '.join(self.covariates)} (Smith procedure)")
        lines.append(f"Exchange:  {self.exchange.describe(self.unit)} "
                     f"({self.n_units} units in {self.n_blocks} blocks)")
        stat = f"{name}{'(' + str(self.df) + ')' if self.stat_type == 'chi2' else ''}"
        lines.append(f"Statistic: {stat} = {self.statistic:.3f}")
        p = "< 0.001" if self.p_value < 0.001 else f"= {self.p_value:.3f}"
        lines.append(f"p-value:   {p}" + ("" if self.stat_type == "chi2" else f" ({self.alternative})"))
        run = f"Resamples: {self.B_used} of {self.B_run} permutations used"
        if self.stopped_early:
            run += f" (stopped early after {self.sequential} exceedances; maximum {self.B})"
        lines.append(run)
        return "\n".join(lines)


def perm_test(
    model: LMMResult,
    term: str,
    unit: str,
    exchange: Exchange,
    method: str = "auto",
    time: str | None = None,
    coef: str | list[str] | None = None,
    alternative: str = "two-sided",
    B: int = 4999,
    seed: int | None = None,
    variable: str | None = None,
    covariates=None,
    sequential: int | None = None,
    statfun=None,
    n_jobs: int = 1,
    draws: np.ndarray | None = None,
) -> PermResult:
    """Permutation test of a fixed-effect term.

    Parameters mirror ``perm_test()`` in the R package.

    ``statfun`` (optional) replaces the Wald statistic of ``term`` by any
    number computed from a fitted model, such as the latency or onset of an
    effect read from predicted curves: a function taking the fitted model
    (:class:`LMMResult`) and returning a float. The null hypothesis is still
    that of ``term`` (Freedman-Lane builds the reduced model without it;
    relabelling permutes its unit-level variable); only the statistic read
    from each refit changes. ``alternative`` applies to the value returned.
    Each refit passed to it carries its data (``fit.data``: the relabelled
    data, or the permuted response under Freedman-Lane), so it can use
    ``fit.predict()`` and the columns of the data as with the original
    model. Refits for which it fails or returns NaN are excluded. With
    ``n_jobs > 1`` it is sent to worker processes: define it at module level
    (with :func:`functools.partial` for extra arguments) rather than as a
    lambda typed in an interactive session.

    ``draws`` (advanced)
    gives the permutations as a matrix with one column per resample: value
    codes of the units for relabelling, source units for Freedman-Lane, or
    signs of the blocks for sign-flipping (0-based, units, blocks and values
    in order of first appearance).
    """
    if method not in ("auto", "relabel", "freedman-lane"):
        raise ValueError("`method` must be 'auto', 'relabel' or 'freedman-lane'.")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("`alternative` must be 'two-sided', 'greater' or 'less'.")
    if B < 1:
        raise ValueError("`B` must be a positive integer.")
    if sequential is not None and sequential < 1:
        raise ValueError("`sequential` must be a positive integer.")
    if model.data is None:
        raise ValueError("The model must be fitted with lmer() so that its data "
                         "are available.")
    _check_statfun(statfun, coef)
    test = resolve_test(model, term, coef, method, variable=variable, unit=unit,
                        covariates=covariates)
    if statfun is not None:
        test = ResolvedTest(method=test.method, variable=test.variable,
                            coefs=[_statfun_label(statfun)], type="custom")
    if test.type == "chi2" and alternative != "two-sided":
        raise ValueError("One-sided alternatives are only available for terms "
                         "with a single coefficient.")
    covs = None
    if covariates is not None:
        model = smith_adjust(model, test.variable, covariates, unit)
        covs = _covariate_names(covariates)
    elif test.method == "relabel":
        check_unit_confounds(model, test.variable, unit)
    if test.method == "relabel":
        engine = RelabelEngine(model, test.variable, unit, exchange)
    else:
        engine = FreedmanLaneEngine(model, term, unit, exchange, time=time)
    _check_space(engine.space, B, exchange, unit)
    observed = statistic(model, test.coefs, test.type, statfun)
    if np.isnan(observed):
        raise ValueError("The observed statistic is not available.")
    if draws is None:
        draws = engine.draw(B, np.random.default_rng(seed))
    else:
        draws = np.asarray(draws)
        B = draws.shape[1]
    p_alt = "greater" if test.type == "chi2" else alternative

    if sequential is None:
        null, status = run_refits(engine, draws, range(B), test.coefs, test.type,
                                  n_jobs, statfun)
        stopped = False
    else:
        batch = max(100, 10 * (os.cpu_count() if n_jobs in (-1, None) else n_jobs))
        null = np.array([])
        status: list[str] = []
        stopped = False
        done = 0
        while done < B:
            idx = range(done, min(B, done + batch))
            s, st = run_refits(engine, draws, idx, test.coefs, test.type, n_jobs,
                               statfun)
            null = np.concatenate([null, s])
            status += st
            done = idx[-1] + 1
            ok = np.array([x == "ok" for x in status])
            ext = np.cumsum(ok & _is_extreme(observed, null, p_alt))
            if ext[-1] >= sequential:
                last = int(np.argmax(ext >= sequential)) + 1
                null, status, stopped = null[:last], status[:last], True
                break
    null = np.asarray(null, dtype=float)
    used = np.array([s == "ok" for s in status]) & ~np.isnan(null)
    null_used = np.where(used, null, np.nan)
    B_run = len(null)
    if (B_run - used.sum()) / B_run > 0.05:
        why = ("failed, did not converge or gave no value of `statfun`"
               if statfun is not None else "failed or did not converge")
        warnings.warn(f"{B_run - used.sum()} of {B_run} refits {why} and were "
                      "excluded.", stacklevel=2)
    p = sequential / used.sum() if stopped else perm_pvalue(observed, null_used, p_alt)
    return PermResult(
        term=term, coefs=test.coefs, method=test.method, variable=test.variable,
        covariates=covs, statistic=observed, stat_type=test.type,
        df=len(test.coefs), p_value=float(p), alternative=alternative,
        null=null_used, status=status, unit=unit, exchange=exchange,
        n_units=engine.n_units, n_blocks=engine.space.n_blocks, B=B,
        B_used=int(used.sum()), B_run=B_run, sequential=sequential,
        stopped_early=stopped, seed=seed,
    )


def _check_space(space, B, exchange, unit):
    if space.uninformative == space.n_blocks:
        raise ValueError("No permutation can change the data: the tested "
                         "variable takes a single value within every block.")
    if space.uninformative > 0 and exchange.type == "signflip":
        raise ValueError(f"{space.uninformative} of {space.n_blocks} blocks "
                         "contain a single value of the tested variable; "
                         "exch_signflip() requires both values in every block.")
    if space.uninformative > 0 and exchange.type == "within":
        warnings.warn(f"{space.uninformative} of {space.n_blocks} blocks contain "
                      "a single value of the tested variable and do not "
                      "contribute to the permutation distribution.", stacklevel=3)
    if space.log_n < np.log(B):
        total = int(round(np.exp(space.log_n)))
        warnings.warn(f"Only {total} distinct relabellings of `{unit}` exist, "
                      f"fewer than B = {B}; permutations are drawn with "
                      "replacement and the test can be conservative.",
                      stacklevel=3)
