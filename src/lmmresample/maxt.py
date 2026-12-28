"""Family-wise permutation tests (max-t and min-p) across terms and models."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .engines import FreedmanLaneEngine, RelabelEngine
from .exchange import Exchange
from .lmm import LMMResult
from .perm import (
    _check_space,
    _check_statfun,
    _statfun_label,
    check_unit_confounds,
    perm_pvalue,
    resolve_test,
    smith_adjust,
    statistic,
)
from .terms import term_info


@dataclass
class PermSpec:
    model: LMMResult
    terms: list[str]
    coef: list[str] | None = None
    variable: str | None = None
    covariates: object = None
    family: bool = True
    statfun: object = None  # Callable[[LMMResult], float] | None


def perm_spec(model: LMMResult, term: str | list[str], coef=None, variable=None,
              covariates=None, family: bool = True, statfun=None) -> PermSpec:
    """Tests of one or more terms of a model, for :func:`perm_maxt`.

    With relabelling, all terms of a specification share one refit per
    permutation. ``family=False`` runs the tests with the same permutations
    but leaves them out of the family-wise correction.

    ``statfun`` replaces the Wald statistic by any number computed from the
    fitted model (see :func:`perm_test`); the null hypothesis is still that
    of ``term``. It needs a single term. :func:`perm_maxt` uses its absolute
    value, so the test is two-sided, and families that include it are
    combined by min-p, which ranks each test against its own null
    distribution and needs no standardisation. To test the same term with
    its Wald statistic and with ``statfun`` in one family, give two
    specifications; all tests use the same permutations.
    """
    terms = [term] if isinstance(term, str) else list(term)
    if not terms or len(set(terms)) != len(terms):
        raise ValueError("`term` must be one or more distinct term labels.")
    if coef is not None and len(terms) > 1:
        raise ValueError("`coef` can only be given with a single term.")
    _check_statfun(statfun, coef)
    if statfun is not None and len(terms) > 1:
        raise ValueError("`statfun` can only be given with a single term.")
    for t in terms:
        term_info(model, t)
    return PermSpec(model=model, terms=terms, coef=coef, variable=variable,
                    covariates=covariates, family=family, statfun=statfun)


# ------------------------------------------------------------- adjustments
def maxt_adjust(observed: np.ndarray, null: np.ndarray, method: str) -> np.ndarray:
    k, n = len(observed), null.shape[0]
    if n == 0:
        return np.full(k, np.nan)
    tol = 1e-8 * np.maximum(1.0, observed)
    if method == "single-step":
        mx = null.max(axis=1)
        return np.array([(np.sum(mx >= observed[j] - tol[j]) + 1) / (n + 1)
                         for j in range(k)])
    order = np.argsort(-observed, kind="stable")
    p = np.empty(k)
    for r, j in enumerate(order):
        mx = null[:, order[r:]].max(axis=1)
        p[j] = (np.sum(mx >= observed[j] - tol[j]) + 1) / (n + 1)
    p[order] = np.maximum.accumulate(p[order])
    return p


def _column_pvalues(observed, null):
    allv = np.vstack([observed, null])
    n = allv.shape[0]
    ranks = pd.DataFrame(allv).rank(method="min").to_numpy()
    return (n - ranks + 1) / n


def minp_adjust(observed: np.ndarray, null: np.ndarray, method: str) -> np.ndarray:
    k = len(observed)
    if null.shape[0] == 0:
        return np.full(k, np.nan)
    pv = _column_pvalues(observed, null)
    p_obs = pv[0]
    tol = 1e-12
    if method == "single-step":
        mn = pv.min(axis=1)
        return np.array([np.mean(mn <= p_obs[j] + tol) for j in range(k)])
    order = np.argsort(p_obs, kind="stable")
    p = np.empty(k)
    for r, j in enumerate(order):
        mn = pv[:, order[r:]].min(axis=1)
        p[j] = np.mean(mn <= p_obs[j] + tol)
    p[order] = np.maximum.accumulate(p[order])
    return p


# --------------------------------------------------------------- execution
def _maxt_chunk(groups, idx):
    out = np.full((len(idx), sum(len(g["coefs"]) for g in groups)), np.nan)
    status = np.empty(out.shape, dtype=object)
    for i, b in enumerate(idx):
        col = 0
        for g in groups:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = g["engine"].refit(
                        g["draws"], b,
                        with_data=any(sf is not None for sf in g["statfuns"]))
                st = "ok" if fit.converged else "nonconverged"
            except Exception:  # noqa: BLE001
                fit, st = None, "failed"
            for coefs, type_, sf in zip(g["coefs"], g["types"], g["statfuns"]):
                v = statistic(fit, coefs, type_, sf)
                out[i, col] = v
                status[i, col] = st if not np.isnan(v) or st != "ok" else "failed"
                col += 1
    return out, status


@dataclass
class MaxtResult:
    results: pd.DataFrame
    null: np.ndarray = field(repr=False)
    status: np.ndarray = field(repr=False)
    method: str = ""
    variable: str | None = None
    combine: str = ""
    adjust: str = ""
    unit: str = ""
    exchange: Exchange | None = None
    n_units: int = 0
    n_blocks: int = 0
    B: int = 0
    B_used: int = 0
    seed: int | None = None

    def __repr__(self) -> str:
        tab = self.results.copy()
        fmt = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"  # noqa: E731
        tab["p (family-wise)"] = [fmt(p) if f else "(not in family)"
                                  for p, f in zip(tab["p_adjusted"], tab["in_family"])]
        tab["p (unadjusted)"] = [fmt(p) for p in tab["p_value"]]
        tab["statistic"] = tab["statistic"].map(lambda x: f"{x:.3f}")
        lines = [
            f"Family-wise permutation tests ({self.combine}, {self.adjust})", "",
            f"Method:    {'Relabelling' if self.method == 'relabel' else 'Freedman-Lane residual permutation'}",
        ]
        if self.variable:
            lines.append(f"Relabels:  `{self.variable}`")
        lines += [f"Exchange:  {self.exchange.describe(self.unit)} "
                  f"({self.n_units} units in {self.n_blocks} blocks)",
                  f"Resamples: {self.B_used} of {self.B} permutations used", "",
                  tab[["test", "stat", "statistic", "p (unadjusted)",
                       "p (family-wise)"]].to_string(index=False)]
        return "\n".join(lines)


def perm_maxt(
    specs: dict[str, PermSpec],
    unit: str,
    exchange: Exchange,
    method: str = "auto",
    time: str | None = None,
    combine: str = "auto",
    adjust: str = "step-down",
    B: int = 4999,
    seed: int | None = None,
    n_jobs: int = 1,
    draws: np.ndarray | None = None,
) -> MaxtResult:
    """Family-wise permutation tests with the same permutation for all tests.

    ``specs`` maps labels to specifications from :func:`perm_spec`. ``combine``
    is ``"max-t"`` (all statistics single-coefficient t), ``"min-p"`` (for
    statistics on different scales) or ``"auto"``.
    """
    if not specs:
        raise ValueError("At least one specification is needed.")
    if combine not in ("auto", "max-t", "min-p"):
        raise ValueError("`combine` must be 'auto', 'max-t' or 'min-p'.")
    if adjust not in ("step-down", "single-step"):
        raise ValueError("`adjust` must be 'step-down' or 'single-step'.")
    names = list(specs)
    tests = []
    for name in names:
        s = specs[name]
        for t in s.terms:
            label = f"{name}/{t}" if len(s.terms) > 1 else name
            tests.append(dict(spec=name, term=t, label=label))

    def resolve_all(m):
        return [resolve_test(specs[t["spec"]].model, t["term"], specs[t["spec"]].coef,
                             m, variable=specs[t["spec"]].variable, unit=unit,
                             covariates=specs[t["spec"]].covariates) for t in tests]

    resolved = resolve_all(method)
    if method == "auto" and len({r.method for r in resolved}) > 1:
        resolved = resolve_all("freedman-lane")
    resampling = resolved[0].method
    statfuns = [specs[t["spec"]].statfun for t in tests]
    types = ["custom" if sf is not None else r.type for sf, r in zip(statfuns, resolved)]
    labels = [[_statfun_label(sf)] if sf is not None else r.coefs
              for sf, r in zip(statfuns, resolved)]
    in_family = np.array([specs[t["spec"]].family for t in tests])
    if not in_family.any():
        raise ValueError("At least one specification must be in the family.")
    if combine == "auto":
        combine = "max-t" if all(types[i] == "t" for i in np.flatnonzero(in_family)) else "min-p"
    if combine == "max-t" and any(types[i] != "t" for i in np.flatnonzero(in_family)):
        raise ValueError("With combine='max-t' every tested term must have a "
                         "single coefficient and no custom statistic; use "
                         "combine='min-p'.")
    if resampling == "relabel":
        variables = {r.variable for r in resolved}
        if len(variables) > 1:
            raise ValueError(f"With relabelling, all specifications must relabel "
                             f"the same variable; found {sorted(variables)}.")

    models = {}
    for name in names:
        s = specs[name]
        m = s.model
        if resampling == "relabel":
            var = resolved[[t["spec"] for t in tests].index(name)].variable
            if s.covariates is not None:
                m = smith_adjust(m, var, s.covariates, unit)
            else:
                check_unit_confounds(m, var, unit)
        models[name] = m

    # Refit groups: one per specification with relabelling (all its terms
    # share the refit), one per test with Freedman-Lane
    group_keys = [t["spec"] for t in tests] if resampling == "relabel" else list(range(len(tests)))
    groups = []
    for key in dict.fromkeys(group_keys):
        idx = [i for i, k in enumerate(group_keys) if k == key]
        name = tests[idx[0]]["spec"]
        m = models[name]
        if resampling == "relabel":
            eng = RelabelEngine(m, resolved[idx[0]].variable, unit, exchange)
        else:
            eng = FreedmanLaneEngine(m, tests[idx[0]]["term"], unit, exchange, time=time)
        groups.append(dict(tests=idx, engine=eng, model=m,
                           coefs=[labels[i] for i in idx],
                           types=[types[i] for i in idx],
                           statfuns=[statfuns[i] for i in idx]))
    ref = groups[0]["engine"]
    _check_space(ref.space, B, exchange, unit)
    for g in groups[1:]:
        e = g["engine"]
        if set(map(str, e.unit_ids)) != set(map(str, ref.unit_ids)):
            raise ValueError(f"Specification '{tests[g['tests'][0]]['label']}' does "
                             "not have the same units as the first one.")
        if resampling == "relabel":
            pos = pd.Index(e.unit_ids).get_indexer(ref.unit_ids)
            if not np.array_equal(e.unit_values[pos], ref.unit_values):
                raise ValueError(f"Specification '{tests[g['tests'][0]]['label']}' "
                                 "assigns different values of the tested "
                                 "variable to the same units.")

    observed = np.empty(len(tests))
    for g in groups:
        for i, coefs, type_, sf in zip(g["tests"], g["coefs"], g["types"],
                                       g["statfuns"]):
            v = statistic(g["model"], coefs, type_, sf)
            observed[i] = v if type_ == "chi2" else abs(v)
    if np.isnan(observed).any():
        raise ValueError("The observed statistic is not available for some tests.")

    ref_draws = ref.draw(B, np.random.default_rng(seed)) if draws is None else np.asarray(draws)
    B = ref_draws.shape[1]
    for g in groups:
        g["draws"] = ref_draws if g is groups[0] else g["engine"].translate(ref_draws, ref)
    order = [i for g in groups for i in g["tests"]]
    work = [dict(engine=g["engine"], draws=g["draws"], coefs=g["coefs"],
                 types=g["types"], statfuns=g["statfuns"]) for g in groups]
    if n_jobs == 1 or B < 2:
        stats, status = _maxt_chunk(work, range(B))
    else:
        from joblib import Parallel, delayed

        n = os.cpu_count() if n_jobs in (-1, None) else n_jobs
        chunks = [c for c in np.array_split(np.arange(B), 4 * n) if len(c)]
        res = Parallel(n_jobs=n)(delayed(_maxt_chunk)(work, c) for c in chunks)
        stats = np.vstack([r[0] for r in res])
        status = np.vstack([r[1] for r in res])
    null = np.full((B, len(tests)), np.nan)
    stat_mat = np.empty((B, len(tests)), dtype=object)
    null[:, order] = np.where(status == "ok", np.abs(stats), np.nan)
    stat_mat[:, order] = status

    complete = ~np.isnan(null[:, in_family]).any(axis=1)
    if (~complete).sum() / B > 0.05:
        warnings.warn(f"{(~complete).sum()} of {B} permutations had at least one "
                      "failed or non-convergent refit and were excluded.", stacklevel=2)
    p_unadj = np.array([
        perm_pvalue(observed[j], null[complete if in_family[j] else ~np.isnan(null[:, j]), j],
                    "greater")
        for j in range(len(tests))])
    p_adj = np.full(len(tests), np.nan)
    nu = null[complete][:, in_family]
    p_adj[in_family] = (maxt_adjust if combine == "max-t" else minp_adjust)(
        observed[in_family], nu, adjust)
    results = pd.DataFrame(dict(
        test=[t["label"] for t in tests],
        term=[t["term"] for t in tests],
        coef=[", ".join(lab) for lab in labels],
        stat=[f"|{lab[0]}|" if ty == "custom" else
              f"chi2({len(lab)})" if ty == "chi2" else "|t|"
              for lab, ty in zip(labels, types)],
        statistic=observed, p_value=p_unadj, p_adjusted=p_adj, in_family=in_family,
    ))
    return MaxtResult(results=results, null=null, status=stat_mat, method=resampling,
                      variable=resolved[0].variable if resampling == "relabel" else None,
                      combine=combine, adjust=adjust, unit=unit, exchange=exchange,
                      n_units=ref.n_units, n_blocks=ref.space.n_blocks, B=B,
                      B_used=int(complete.sum()), seed=seed)
