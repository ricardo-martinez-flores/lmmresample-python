"""Resampling engines: how a permuted data set is built and refitted.

* Relabelling: the values of a variable constant within units are
  reassigned among units; the model is refitted with the new values.
* Freedman-Lane: the residuals of the model without the tested term are
  exchanged between units (or sign-flipped by block) and added back to its
  fitted values; the full model is refitted to the new response.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .exchange import (
    Exchange,
    build_units,
    count_permutations,
    encode_values,
    generate_permutations,
    generate_relabels,
    unique_in_order,
)
from .lmm import LMMResult, _variables, fit_design, lmer
from .terms import random_terms_above_units, reduced_formula


class RelabelEngine:
    method = "relabel"

    def __init__(self, model: LMMResult, variable: str, unit: str,
                 exchange: Exchange):
        data = model.data
        u = build_units(data, variable, unit, exchange)
        values = data[variable].iloc[u.first_row]
        self.codes, self.distinct = encode_values(values, exchange)
        self.space = count_permutations(values.to_numpy(), u.block, exchange.type)
        self.model = model
        self.variable = variable
        self.exchange = exchange
        self.units = u
        self.n_units = len(u.ids)
        # Only the columns of the fixed effects are needed to refit: copying
        # them alone is much cheaper than copying the whole data set
        cols = [c for c in data.columns
                if c in _variables(model.design.parsed.fixed) or c == variable]
        self.base = data[cols]

    @property
    def unit_ids(self):
        return self.units.ids

    @property
    def unit_values(self):
        return np.asarray(self.model.data[self.variable].iloc[self.units.first_row]
                          .astype(str))

    def translate(self, draws: np.ndarray, ref: "RelabelEngine") -> np.ndarray:
        """Express draws of another engine on the same units in this
        engine's order of units and coding of values."""
        unit_map = pd.Index(ref.units.ids).get_indexer(self.units.ids)
        code_map = pd.Index([str(v) for v in self.distinct]).get_indexer(
            [str(v) for v in ref.distinct])
        return code_map[draws[unit_map, :]]

    def draw(self, B: int, rng: np.random.Generator) -> np.ndarray:
        return generate_relabels(self.codes, self.units.block,
                                 self.exchange.type, B, rng)

    def make_data(self, draws: np.ndarray, b: int) -> pd.DataFrame:
        newdata = self.base.copy()
        newvals = self.distinct[draws[:, b]][self.units.row_unit]
        col = newdata[self.variable]
        if isinstance(col.dtype, pd.CategoricalDtype):
            newvals = pd.Categorical(newvals, categories=col.cat.categories)
        newdata[self.variable] = newvals
        return newdata

    def refit(self, draws: np.ndarray, b: int, with_data: bool = False) -> LMMResult:
        m = self.model
        data = self.make_data(draws, b)
        design = m.design.with_fixed_data(data)
        fit = fit_design(design, m.y, reml=m.reml, start=m.theta, warn=False)
        if with_data:  # for custom statistics computed from the refit
            fit.data = data
        return fit


class FreedmanLaneEngine:
    method = "freedman-lane"

    def __init__(self, model: LMMResult, term: str, unit: str,
                 exchange: Exchange, time: str | None = None):
        data = model.data
        u = build_units(data, None, unit, exchange)
        self.reduced_formula = reduced_formula(model, term)
        try:
            fit_r = lmer(self.reduced_formula, data, reml=model.reml)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"The reduced model (without '{term}') could not be fitted: {e}"
            ) from e
        keep = random_terms_above_units(fit_r, data, u.block[u.row_unit])
        self.fitted_r = fit_r.predict(include_random=keep)
        self.resid_r = model.y - self.fitted_r
        n_units = len(u.ids)
        sizes = np.bincount(u.row_unit, minlength=n_units)
        if exchange.type != "signflip":
            if np.any(sizes > 1) and time is None:
                raise ValueError(
                    "Permuting residuals between units with several rows "
                    "requires `time`, so that samples are matched by their "
                    "time within the unit; or use exch_signflip(), which does "
                    "not move residuals between units.")
            same = pd.Series(sizes).groupby(u.block).nunique()
            if (same > 1).any():
                raise ValueError(
                    "Permuting residuals between units requires units of "
                    "equal size within each block; use exch_signflip(), which "
                    "accepts units of any size.")
        tvals = np.arange(len(u.row_unit)) if time is None else data[time].to_numpy()
        self.ord = np.lexsort((tvals, u.row_unit))
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])[:n_units]
        pos = np.empty(len(u.row_unit), dtype=int)
        within = np.concatenate([np.arange(s) for s in sizes]) if n_units else np.array([], int)
        pos[self.ord] = within
        self.pos = pos
        if exchange.type != "signflip" and time is not None and np.any(sizes > 1):
            grids = {}
            for i in range(n_units):
                sl = self.ord[self.offsets[i] : self.offsets[i] + sizes[i]]
                grids[i] = tvals[sl]
            for blk in unique_in_order(u.block):
                members = np.flatnonzero(u.block == blk)
                ref = grids[members[0]]
                if not all(np.allclose(grids[m], ref) for m in members):
                    raise ValueError(
                        "Units exchanged within the same block have different "
                        "time points; use exch_signflip() otherwise.")
        self.block_ids = unique_in_order(u.block)
        self.block_of_row = pd.Index(self.block_ids).get_indexer(u.block[u.row_unit])
        self.space = count_permutations(u.ids, u.block, exchange.type)
        if exchange.type == "signflip":
            self.space.uninformative = 0
        self.model = model
        self.exchange = exchange
        self.units = u
        self.n_units = n_units

    @property
    def unit_ids(self):
        return self.units.ids

    def translate(self, draws: np.ndarray, ref: "FreedmanLaneEngine") -> np.ndarray:
        if self.exchange.type == "signflip":
            return draws[pd.Index(ref.block_ids).get_indexer(self.block_ids), :]
        unit_map = pd.Index(ref.units.ids).get_indexer(self.units.ids)
        inv = pd.Index(self.units.ids).get_indexer(ref.units.ids)
        return inv[draws[unit_map, :]]

    def draw(self, B: int, rng: np.random.Generator) -> np.ndarray:
        if self.exchange.type == "signflip":
            return rng.choice(np.array([-1, 1]), size=(len(self.block_ids), B))
        return generate_permutations(self.units.block, B, rng)

    def make_response(self, draws: np.ndarray, b: int) -> np.ndarray:
        if self.exchange.type == "signflip":
            e = self.resid_r * draws[self.block_of_row, b]
        else:
            source = draws[self.units.row_unit, b]
            e = self.resid_r[self.ord[self.offsets[source] + self.pos]]
        return self.fitted_r + e

    def refit(self, draws: np.ndarray, b: int, with_data: bool = False) -> LMMResult:
        m = self.model
        y = self.make_response(draws, b)
        fit = fit_design(m.design, y, reml=m.reml, start=m.theta, warn=False)
        if with_data:  # for custom statistics computed from the refit
            fit.data = m.data.assign(**{m.design.parsed.response: y})
        return fit
