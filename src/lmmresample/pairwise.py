"""Pairwise comparisons between the levels of a factor, as one family."""

from __future__ import annotations

import itertools
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .boot import boot_ci
from .exchange import Exchange
from .lmm import LMMResult, lmer
from .maxt import MaxtResult, perm_maxt, perm_spec
from .terms import fixed_terms, _factors


def _holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    adj[order] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    return adj


@dataclass
class PairwiseResult:
    results: pd.DataFrame
    maxt: MaxtResult = field(repr=False)
    models: dict = field(repr=False)
    factor: str = ""
    term: str = ""
    adjust: str = ""

    def __repr__(self) -> str:
        tab = self.results.copy()
        for c in ("estimate", "statistic", "conf_low", "conf_high"):
            if c in tab:
                tab[c] = tab[c].map(lambda x: f"{x:.3f}")
        for c in ("p_value", "p_adjusted"):
            tab[c] = tab[c].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}")
        adj = {"westfall-young": f"Westfall-Young {self.maxt.combine}, step-down",
               "holm": "Holm", "none": "none"}[self.adjust]
        return (f"Pairwise permutation tests of `{self.term}` between levels of "
                f"`{self.factor}`\n\nAdjustment: {adj}\n"
                f"Exchange:   {self.maxt.exchange.describe(self.maxt.unit)}\n\n"
                + tab.drop(columns=["reference", "level"]).to_string(index=False))


def perm_pairwise(
    model: LMMResult,
    factor: str,
    unit: str,
    exchange: Exchange,
    term: str | None = None,
    pairs: list[tuple[str, str]] | None = None,
    adjust: str = "westfall-young",
    time: str | None = None,
    B: int = 4999,
    seed: int | None = None,
    cluster: str | None = None,
    strata: str | None = None,
    ci: str = "expanded",
    level: float = 0.95,
    n_jobs: int = 1,
) -> PairwiseResult:
    """Permutation tests of every pair of levels of ``factor`` (in ``term``),
    as one family with Westfall-Young (default), Holm or no adjustment, and
    optional bootstrap intervals (``cluster``)."""
    if adjust not in ("westfall-young", "holm", "none"):
        raise ValueError("`adjust` must be 'westfall-young', 'holm' or 'none'.")
    term = factor if term is None else term
    data = model.data
    if factor not in data.columns:
        raise KeyError(f"Column `{factor}` not found in the data.")
    values = data[factor]
    if pd.api.types.is_numeric_dtype(values) and not isinstance(values.dtype, pd.CategoricalDtype):
        raise ValueError(f"`{factor}` must be categorical or text.")
    lv = (list(values.cat.remove_unused_categories().cat.categories)
          if isinstance(values.dtype, pd.CategoricalDtype) else sorted(values.astype(str).unique()))
    lv = [str(x) for x in lv]
    if len(lv) < 2:
        raise ValueError(f"`{factor}` must have at least two levels.")
    term_vars = None
    for t in fixed_terms(model):
        if _factors(t) == frozenset(x.strip() for x in term.split(":")):
            term_vars = _factors(t)
    if term_vars is None:
        raise ValueError(f"'{term}' is not a fixed-effect term of the model.")
    if factor not in term_vars:
        raise ValueError(f"'{term}' does not contain `{factor}`.")
    if pairs is None:
        pairs = list(itertools.combinations(lv, 2))
    pairs = [(str(a), str(b)) for a, b in pairs]
    bad = {x for p in pairs for x in p} - set(lv)
    if bad:
        raise ValueError(f"Unknown levels in `pairs`: {sorted(bad)}; levels: {lv}.")

    dummies = {l: re.sub(r"\W", "_", f"pw_{factor}_{l}") for l in lv}
    data_pw = data.copy()
    for l in lv:
        data_pw[dummies[l]] = (values.astype(str) == l).astype(float)
    pattern = re.compile(rf"(?<![\w.]){re.escape(factor)}(?![\w.])")
    refs = list(dict.fromkeys(a for a, _ in pairs))
    models = {}
    for ref in refs:
        repl = "(" + " + ".join(dummies[l] for l in lv if l != ref) + ")"
        f = model.formula
        lhs, rhs = f.split("~", 1)
        models[ref] = lmer(f"{lhs}~{pattern.sub(repl, rhs)}", data_pw, reml=model.reml)
    specs = {}
    for a, b in pairs:
        m = models[a]
        target = (term_vars - {factor}) | {dummies[b]}
        lab = [str(t) for t in fixed_terms(m) if _factors(t) == target]
        specs[f"{b} - {a}"] = perm_spec(m, lab[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fam = perm_maxt(specs, unit=unit, exchange=exchange, method="freedman-lane",
                        time=time, adjust="step-down", B=B, seed=seed, n_jobs=n_jobs)
    res = fam.results
    single = ~res["coef"].str.contains(",")
    est = [models[a].fixef[c] if s else np.nan
           for (a, _), c, s in zip(pairs, res["coef"], single)]
    p = res["p_value"].to_numpy()
    out = pd.DataFrame(dict(
        comparison=list(specs), reference=[a for a, _ in pairs], level=[b for _, b in pairs],
        estimate=est, stat=res["stat"], statistic=res["statistic"], p_value=p,
        p_adjusted={"westfall-young": res["p_adjusted"].to_numpy(),
                    "holm": _holm(p), "none": p}[adjust]))
    if cluster is not None:
        if not single.all():
            raise ValueError("Confidence intervals need one coefficient per pair.")
        out["conf_low"] = np.nan
        out["conf_high"] = np.nan
        for ref in refs:
            rows = [i for i, (a, _) in enumerate(pairs) if a == ref]
            cf = list(res["coef"].iloc[rows])
            bt = boot_ci(models[ref], cluster, ci=ci, level=level, strata=strata,
                         terms=cf, B=B, seed=seed, n_jobs=n_jobs)
            iv = bt.intervals.set_index("term").loc[cf]
            out.loc[rows, "conf_low"] = iv["conf_low"].to_numpy()
            out.loc[rows, "conf_high"] = iv["conf_high"].to_numpy()
    return PairwiseResult(results=out, maxt=fam, models=models, factor=factor,
                          term=term, adjust=adjust)
