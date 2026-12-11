"""Fixed-effect terms of a fitted model: coefficients, interactions, the
reduced model without a term, and the relabelled variable."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from formulaic import model_matrix

from .lmm import LMMResult


def _factors(term) -> frozenset[str]:
    return frozenset(str(f) for f in term.factors if str(f) != "1")


def _norm_label(label: str) -> frozenset[str]:
    return frozenset(x.strip() for x in label.split(":") if x.strip() not in ("", "1"))


@dataclass
class TermInfo:
    label: str
    coefs: list[str]
    higher: list[str]
    others: list[str]  # variables of the higher-order terms not in this term
    in_interaction: bool
    is_column: bool
    factors: frozenset[str]


def fixed_terms(model: LMMResult) -> list:
    return [t for t in model.design.fixed_spec.terms if _factors(t)]


def term_info(model: LMMResult, term: str) -> TermInfo:
    terms = fixed_terms(model)
    want = _norm_label(term)
    match = [t for t in terms if _factors(t) == want]
    if not match:
        labels = [str(t) for t in terms]
        raise ValueError(f"'{term}' is not a fixed-effect term of the model. "
                         f"Fixed-effect terms: {labels}.")
    t = match[0]
    mine = _factors(t)
    idx = model.design.fixed_spec.term_indices[t]
    coefs = [model.design.x_names[i] for i in idx]
    higher = [h for h in terms if h is not t and mine <= _factors(h)]
    others = sorted(set().union(*[_factors(h) for h in higher]) - mine) if higher else []
    data = model.data
    is_column = len(mine) == 1 and data is not None and next(iter(mine)) in data.columns
    return TermInfo(label=str(t), coefs=coefs, higher=[str(h) for h in higher],
                    others=others, in_interaction=bool(higher),
                    is_column=is_column, factors=mine)


def _evaluate(expr: str, data: pd.DataFrame) -> np.ndarray | None:
    """Numeric columns of a factor expression, or None if not numeric."""
    if expr in data.columns:
        x = data[expr]
        if not pd.api.types.is_numeric_dtype(x):
            return None
        v = x.to_numpy()
        if v.dtype == object:
            # e.g. a column holding a basis matrix per row is not supported
            return None
        return np.asarray(v, dtype=float)[:, None]
    try:
        mm = model_matrix(f"0 + {expr}", data, na_action="ignore")
    except Exception:  # noqa: BLE001
        return None
    if any("[" in c for c in mm.columns):  # categorical encoding
        return None
    return np.asarray(mm, dtype=float)


def centred_vars(model: LMMResult, factors: list[str]) -> bool:
    """Every factor is numeric with column means of zero."""
    for f in factors:
        x = _evaluate(f, model.data)
        if x is None:
            return False
        scale = np.maximum(x.std(axis=0, ddof=1), 1e-12)
        if np.any(np.abs(x.mean(axis=0)) > 1e-6 * scale):
            return False
    return True


def _rhs(labels: list[str], intercept: bool) -> str:
    if not labels:
        return "1" if intercept else "0"
    return " + ".join((["0"] if not intercept else []) + labels)


def _constant_within(data: pd.DataFrame, var: str, group_vars: list[str]) -> bool:
    if var not in data.columns or not all(g in data.columns for g in group_vars):
        return False
    g = data[group_vars].astype(str).agg(":".join, axis=1)
    return bool((data[var].astype(str).groupby(g).nunique() <= 1).all())


def _absorbs(slope: frozenset[str], term: frozenset[str], group_vars: list[str],
             data: pd.DataFrame) -> bool:
    """A random slope that, within its groups, is the same as the term (e.g.
    a condition slope by participant for condition:group with group constant
    within participant)."""
    if slope == term:
        return True
    if not slope or not slope <= term:
        return False
    others = term - slope
    return all(_constant_within(data, v, group_vars) for v in others)


def reduced_formula(model: LMMResult, term: str) -> str:
    """Formula of the model without ``term``, also dropping random slopes that
    would absorb it."""
    info = term_info(model, term)
    spec = model.design.fixed_spec
    has_int = any(not _factors(t) for t in spec.terms)
    fixed = [str(t) for t in fixed_terms(model) if _factors(t) != info.factors]
    parts = [_rhs(fixed, has_int)]
    for b in model.design.blocks:
        group_vars = b.term.group.split(":")
        slopes = [t for t in b.spec.terms if _factors(t)]
        b_int = any(not _factors(t) for t in b.spec.terms)
        keep = [str(t) for t in slopes
                if not _absorbs(_factors(t), info.factors, group_vars, model.data)]
        if not keep and not b_int:
            continue  # nothing left in this random-effects term
        parts.append(f"({_rhs(keep, b_int)} | {b.term.group})")
    return f"{model.design.parsed.response} ~ " + " + ".join(parts)


def relabel_variable(model: LMMResult, term: str, variable: str | None,
                     unit: str | None) -> str:
    info = term_info(model, term)
    data = model.data
    if variable is not None:
        if variable not in info.factors:
            raise ValueError(f"`{variable}` is not a variable of '{term}' "
                             f"(variables: {sorted(info.factors)}).")
        return variable
    if info.is_column:
        return next(iter(info.factors))
    cand = [v for v in info.factors if v in data.columns]
    if unit is not None and unit in data.columns:
        cand = [v for v in cand if _constant_within(data, v, [unit])]
    if len(cand) != 1:
        raise ValueError(f"Cannot tell which variable of '{term}' to relabel; "
                         f"name it with `variable` (the variable constant "
                         f"within each `{unit}`).")
    return cand[0]


def random_terms_above_units(model: LMMResult, data: pd.DataFrame,
                             unit_block: np.ndarray) -> list[str]:
    """Random-effects terms whose grouping factor is constant within each
    block of units: their effects are kept in the fitted values of the
    reduced model, the others are resampled with the residuals."""
    out = []
    for b in model.design.blocks:
        group_vars = b.term.group.split(":")
        if not all(g in data.columns for g in group_vars):
            continue
        g = data[group_vars].astype(str).agg(":".join, axis=1)
        if (g.groupby(np.asarray(unit_block)).nunique() == 1).all():
            out.append(b.term.label)
    return out
