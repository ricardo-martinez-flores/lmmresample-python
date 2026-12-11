"""Exchangeability: which units can be relabelled, and how.

Units are the elements whose labels are exchanged (trials or participants);
blocks are the groups within which they are exchanged. Units, blocks and
distinct values are ordered by first appearance in the data, as in the R
package, so that permutations given as integer matrices mean the same thing
in both implementations (with 0-based indices here).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma, log

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Exchange:
    type: str  # "within", "signflip" or "free"
    block: str | None = None

    def describe(self, unit: str | None = None) -> str:
        what = "units" if unit is None else f"`{unit}`"
        if self.type == "within":
            return f"{what} permuted within `{self.block}`"
        if self.type == "signflip":
            return f"labels of {what} swapped (sign-flipped) by `{self.block}`"
        if self.block is None:
            return f"{what} permuted freely"
        return f"{what} permuted freely within strata `{self.block}`"

    def __repr__(self) -> str:
        return f"<exchangeability> {self.describe()}"


def _check_name(x, arg):
    if not isinstance(x, str) or not x:
        raise ValueError(f"`{arg}` must be a single column name.")


def exch_within(block: str) -> Exchange:
    """Units are permuted within each level of ``block`` (e.g. trials within
    participants)."""
    _check_name(block, "block")
    return Exchange("within", block)


def exch_signflip(block: str) -> Exchange:
    """The two labels are swapped, or not, for all units of each level of
    ``block`` at once (e.g. the conditions of a participant)."""
    _check_name(block, "block")
    return Exchange("signflip", block)


def exch_free(strata: str | None = None) -> Exchange:
    """Units are permuted freely, optionally within ``strata``."""
    if strata is not None:
        _check_name(strata, "strata")
    return Exchange("free", strata)


@dataclass
class Units:
    ids: np.ndarray  # unit identifiers, in order of first appearance
    first_row: np.ndarray  # first data row of each unit
    block: np.ndarray  # block of each unit (as strings)
    row_unit: np.ndarray  # unit index (0-based) of each data row


def build_units(data: pd.DataFrame, variable: str | None, unit: str,
                exchange: Exchange) -> Units:
    if not isinstance(exchange, Exchange):
        raise TypeError("`exchange` must be created with exch_within(), "
                        "exch_signflip() or exch_free().")
    _check_name(unit, "unit")
    needed = [c for c in (variable, unit, exchange.block) if c is not None]
    missing = [c for c in needed if c not in data.columns]
    if missing:
        raise KeyError(f"Column(s) {missing} not found in the data.")
    for c in needed:
        if data[c].isna().any():
            raise ValueError(f"Column `{c}` contains missing values.")
    uid = data[unit].astype(str).to_numpy()
    row_unit, ids = pd.factorize(uid, sort=False)
    first = np.flatnonzero(~pd.Series(row_unit).duplicated().to_numpy())
    if variable is not None:
        n_val = pd.Series(data[variable].astype(str).to_numpy()).groupby(row_unit).nunique()
        if (n_val > 1).any():
            raise ValueError(
                f"`{variable}` must be constant within each `{unit}`: "
                f"{int((n_val > 1).sum())} unit(s) contain more than one value. "
                f"Choose a `unit` at which `{variable}` is defined (e.g. the "
                "trial for a condition, the participant for a group); if unit "
                "identifiers repeat across participants, make them unique.")
    if exchange.block is not None:
        blk = data[exchange.block].astype(str).to_numpy()
        n_blk = pd.Series(blk).groupby(row_unit).nunique()
        if (n_blk > 1).any():
            label = "stratum" if exchange.type == "free" else "block"
            raise ValueError(
                f"Each `{unit}` must belong to a single {label} "
                f"(`{exchange.block}`): {int((n_blk > 1).sum())} unit(s) span "
                "several levels.")
        block = blk[first]
    else:
        block = np.array(["all"] * len(first))
    return Units(ids=np.asarray(ids), first_row=first, block=block,
                 row_unit=row_unit)


@dataclass
class Space:
    log_n: float
    uninformative: int
    n_blocks: int


def count_permutations(values, block, type_: str = "within") -> Space:
    """Number of distinct relabellings (log scale) and number of blocks in
    which the variable has a single value."""
    s = pd.Series(np.asarray(values).astype(str))
    groups = s.groupby(np.asarray(block), sort=False)
    uninformative = int(sum(g.nunique() < 2 for _, g in groups))
    if type_ == "signflip":
        log_n = (groups.ngroups - 1) * log(2)
    else:
        log_n = 0.0
        for _, g in groups:
            counts = g.value_counts().to_numpy()
            log_n += lgamma(len(g) + 1) - sum(lgamma(c + 1) for c in counts)
    return Space(log_n=log_n, uninformative=uninformative, n_blocks=groups.ngroups)


def unique_in_order(x) -> np.ndarray:
    return np.asarray(pd.unique(np.asarray(x)))


def generate_permutations(block, B: int, rng: np.random.Generator) -> np.ndarray:
    """(n_units x B) matrix: for each unit, the unit whose value it receives."""
    block = np.asarray(block)
    n = len(block)
    perms = np.tile(np.arange(n)[:, None], (1, B))
    for blk in unique_in_order(block):
        idx = np.flatnonzero(block == blk)
        if len(idx) > 1:
            for b in range(B):
                perms[idx, b] = idx[rng.permutation(len(idx))]
    return perms


def generate_relabels(codes, block, type_: str, B: int,
                      rng: np.random.Generator) -> np.ndarray:
    """(n_units x B) matrix of value codes after relabelling."""
    codes = np.asarray(codes)
    if type_ == "signflip":
        blocks = unique_in_order(block)
        idx = pd.Index(blocks).get_indexer(np.asarray(block))
        flips = rng.random((len(blocks), B)) < 0.5
        out = np.tile(codes[:, None], (1, B))
        swap = flips[idx, :]
        out[swap] = 1 - out[swap]
        return out
    perms = generate_permutations(block, B, rng)
    return codes[perms]


def encode_values(values, exchange: Exchange):
    distinct = unique_in_order(values)
    if isinstance(values, pd.Categorical) or (
        hasattr(values, "dtype") and isinstance(values.dtype, pd.CategoricalDtype)
    ):
        cats = list(values.cat.categories) if hasattr(values, "cat") else list(values.categories)
        distinct = np.array([c for c in cats if c in set(distinct)], dtype=object)
    if exchange.type == "signflip" and len(distinct) != 2:
        raise ValueError(
            "exch_signflip() requires a variable with exactly two values; "
            f"the tested variable has {len(distinct)}.")
    codes = pd.Index(distinct).get_indexer(np.asarray(values))
    return codes, distinct
