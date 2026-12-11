"""Natural cubic spline bases as in R's ``splines::ns()``, and the centred
version ``centred_ns()`` usable inside model formulas."""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
from formulaic.transforms import TRANSFORMS, stateful_transform
from scipy.interpolate import BSpline


def _bspline_basis(knots: np.ndarray, x: np.ndarray, deriv: int = 0) -> np.ndarray:
    n = len(knots) - 4
    spl = BSpline(knots, np.eye(n), 3, extrapolate=True)
    if deriv:
        spl = spl.derivative(deriv)
    return np.atleast_2d(spl(x))


def ns(x, df: int | None = None, knots=None, intercept: bool = False,
       boundary_knots=None) -> tuple[np.ndarray, dict]:
    """Natural cubic spline basis, as ``splines::ns()`` in R.

    Returns the basis and its parameters (knots), so that it can be
    evaluated again at new values.
    """
    x = np.asarray(x, dtype=float)
    if boundary_knots is None:
        boundary_knots = (np.nanmin(x), np.nanmax(x))
    bk = np.asarray(boundary_knots, dtype=float)
    if knots is None:
        if df is None:
            raise ValueError("Give `df` or `knots`.")
        n_inner = df - 1 - int(intercept)
        if n_inner < 0:
            raise ValueError("`df` is too small.")
        inside = x[(x >= bk[0]) & (x <= bk[1])]
        probs = np.linspace(0, 1, n_inner + 2)[1:-1]
        knots = np.quantile(inside, probs) if n_inner > 0 else np.array([])
    knots = np.asarray(knots, dtype=float)
    aknots = np.sort(np.concatenate([np.repeat(bk, 4), knots]))
    basis = _bspline_basis(aknots, x)
    const = _bspline_basis(aknots, bk, deriv=2)
    # Linear extrapolation outside the boundary knots, as in R
    for side, b in ((x < bk[0], bk[0]), (x > bk[1], bk[1])):
        if np.any(side):
            v = _bspline_basis(aknots, np.array([b]))
            d1 = _bspline_basis(aknots, np.array([b]), deriv=1)
            basis[side] = v + np.outer(x[side] - b, d1[0])
    if not intercept:
        const, basis = const[:, 1:], basis[:, 1:]
    q, _ = la.qr(const.T)  # Householder QR, as qr() in R
    out = (q.T @ basis.T).T[:, 2:]
    return out, dict(knots=knots, boundary_knots=bk, intercept=intercept)


@stateful_transform
def centred_ns(x, df=None, knots=None, intercept=False, boundary_knots=None,
               _state=None):
    """Natural spline basis with columns centred to mean zero.

    In ``y ~ condition * centred_ns(time, 4)`` the condition term is the
    condition effect at the average of the time course, and it can be tested
    while the interaction is in the model. Inside a formula, the knots and
    the centring are kept for predictions on new data.
    """
    x = np.asarray(x, dtype=float)
    if _state is not None and "knots" in _state:
        basis, _ = ns(x, knots=_state["knots"], intercept=_state["intercept"],
                      boundary_knots=_state["boundary_knots"])
        centre = np.asarray(_state["centre"])
    else:
        basis, par = ns(x, df=df, knots=knots, intercept=intercept,
                        boundary_knots=boundary_knots)
        centre = basis.mean(axis=0)
        if _state is not None:
            _state.update(knots=list(par["knots"]),
                          boundary_knots=list(par["boundary_knots"]),
                          intercept=intercept, centre=list(centre))
    out = basis - centre
    return {str(i + 1): out[:, i] for i in range(out.shape[1])}


# Make centred_ns() available inside formulas
TRANSFORMS["centred_ns"] = centred_ns
