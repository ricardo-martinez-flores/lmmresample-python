"""Linear mixed-effects models fitted by profiled (RE)ML, as in lme4.

The algorithm is that of lme4 (Bates, Mächler, Bolker & Walker, 2015): the
random effects are written as ``b = Lambda(theta) u`` with spherical ``u``;
for a given ``theta`` the fixed effects and ``u`` solve a penalized least
squares problem through a Cholesky factorization, and the (RE)ML criterion
profiled over ``beta`` and ``sigma`` is minimized over ``theta`` alone.

The cross-products of the design (``Z'Z``, ``Z'X``, ``X'X``) are computed
once per data set, so evaluating the criterion costs one Cholesky
factorization of a ``q x q`` matrix (``q`` = number of random effects),
whatever the number of samples. Refitting with a new response (as in
Freedman-Lane permutation) only updates ``Z'y`` and ``X'y``.
"""

from __future__ import annotations

import warnings

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.optimize as opt
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from formulaic import model_matrix

from .formula import ParsedFormula, RandomTerm, parse_formula


class ConvergenceWarning(UserWarning):
    """The optimizer of the variance parameters did not converge."""


def join_columns(data: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Identifier of the combination of several columns ("a:b"), vectorised."""
    cols = [data[c].astype(str) for c in columns]
    if len(cols) == 1:
        return cols[0]
    return cols[0].str.cat(cols[1:], sep=":")


# --------------------------------------------------------------------- design
@dataclass
class _Block:
    term: RandomTerm
    k: int  # columns of the term's design (e.g. 2 for 1 + x)
    n_levels: int
    offset: int  # first column of the block in Z
    theta_offset: int
    columns: list[str]
    levels: np.ndarray
    spec: object = field(repr=False, default=None)  # model spec of the term

    @property
    def n_theta(self) -> int:
        return self.k * (self.k + 1) // 2

    @property
    def size(self) -> int:
        return self.k * self.n_levels


@dataclass
class Design:
    """Model matrices of a mixed model, independent of the response."""

    parsed: ParsedFormula
    X: np.ndarray
    x_names: list[str]
    Z: sp.csc_matrix
    blocks: list[_Block]
    rows: np.ndarray  # rows of the data used (after removing missing values)
    fixed_spec: object = field(repr=False, default=None)

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def p(self) -> int:
        return self.X.shape[1]

    @property
    def q(self) -> int:
        return self.Z.shape[1]

    @property
    def n_theta(self) -> int:
        return sum(b.n_theta for b in self.blocks)

    def with_fixed_data(self, data: pd.DataFrame) -> "Design":
        """Same random-effects design with the fixed effects re-evaluated on
        ``data`` (same rows as the fit). The cached Z'Z is reused."""
        X = np.asarray(self.fixed_spec.get_model_matrix(data), dtype=float)
        new = Design(parsed=self.parsed, X=X, x_names=self.x_names, Z=self.Z,
                     blocks=self.blocks, rows=self.rows,
                     fixed_spec=self.fixed_spec)
        old = getattr(self, "_cross_cache", None)
        if old is not None:
            new._cross_cache = dict(ZtZ=old["ZtZ"], ZtZ_dense=old["ZtZ_dense"],
                                    ZtX=np.asarray(self.Z.T @ X), XtX=X.T @ X)
        return new

    def theta_lower(self) -> np.ndarray:
        """Lower bounds: 0 for the diagonal of each relative Cholesky factor."""
        lower = []
        for b in self.blocks:
            for j in range(b.k):  # column-major lower triangle, as in lme4
                for i in range(j, b.k):
                    lower.append(0.0 if i == j else -np.inf)
        return np.array(lower)

    def theta_start(self) -> np.ndarray:
        start = []
        for b in self.blocks:
            for j in range(b.k):
                for i in range(j, b.k):
                    start.append(1.0 if i == j else 0.0)
        return np.array(start)

    def templates(self, theta: np.ndarray) -> list[np.ndarray]:
        """Lower-triangular relative Cholesky factor of each term."""
        out = []
        for b in self.blocks:
            T = np.zeros((b.k, b.k))
            th = theta[b.theta_offset : b.theta_offset + b.n_theta]
            idx = 0
            for j in range(b.k):
                for i in range(j, b.k):
                    T[i, j] = th[idx]
                    idx += 1
            out.append(T)
        return out


def _complete_rows(data: pd.DataFrame, variables: set[str]) -> np.ndarray:
    cols = [v for v in variables if v in data.columns]
    return np.flatnonzero(data[cols].notna().all(axis=1).to_numpy())


def _variables(expr: str) -> set[str]:
    import re

    return set(re.findall(r"[A-Za-z_.][A-Za-z0-9_.]*", expr))


def build_design(formula: str | ParsedFormula, data: pd.DataFrame) -> Design:
    parsed = parse_formula(formula) if isinstance(formula, str) else formula
    variables = _variables(parsed.fixed_formula)
    for t in parsed.random:
        variables |= _variables(t.expr) | set(t.group.split(":"))
    rows = _complete_rows(data, variables)
    d = data.iloc[rows].reset_index(drop=True)
    mm = model_matrix(parsed.fixed, d, na_action="raise")
    X = np.asarray(mm, dtype=float)
    x_names = list(mm.columns)
    terms = []
    for t in parsed.random:
        if t.group in d.columns:
            g = d[t.group]
        else:
            g = join_columns(d, t.group.split(":"))
        codes, levels = pd.factorize(g, sort=True)
        terms.append((t, codes, levels))
    # As in lme4, terms are ordered by decreasing number of levels
    terms.sort(key=lambda x: -len(x[2]))
    blocks: list[_Block] = []
    z_parts = []
    offset = theta_offset = 0
    for t, codes, levels in terms:
        tm = model_matrix(t.expr, d, na_action="raise")
        Xt = np.asarray(tm, dtype=float)
        k = Xt.shape[1]
        G = len(levels)
        # Column of row r for term column j: codes[r] * k + j (level-major)
        rr = np.repeat(np.arange(len(d)), k)
        cc = (codes[:, None] * k + np.arange(k)[None, :]).ravel()
        Zt = sp.csc_matrix((Xt.ravel(), (rr, cc)), shape=(len(d), G * k))
        z_parts.append(Zt)
        blocks.append(
            _Block(
                term=t,
                k=k,
                n_levels=G,
                offset=offset,
                theta_offset=theta_offset,
                columns=list(tm.columns),
                levels=np.asarray(levels),
                spec=tm.model_spec,
            )
        )
        offset += G * k
        theta_offset += k * (k + 1) // 2
    Z = sp.hstack(z_parts, format="csc")
    return Design(
        parsed=parsed,
        X=X,
        x_names=x_names,
        Z=Z,
        blocks=blocks,
        rows=rows,
        fixed_spec=mm.model_spec,
    )


# ---------------------------------------------------------- profiled deviance
# Above this number of random effects the criterion uses sparse matrices.
DENSE_MAX_Q = 1000


def _cross(design: Design) -> dict:
    """Cross-products of the design, computed once and cached."""
    cache = getattr(design, "_cross_cache", None)
    if cache is None:
        Z, X = design.Z, design.X
        ZtZ = (Z.T @ Z).tocsc()
        cache = dict(
            ZtZ=ZtZ,
            ZtZ_dense=ZtZ.toarray() if design.q <= DENSE_MAX_Q else None,
            ZtX=np.asarray(Z.T @ X),
            XtX=X.T @ X,
        )
        design._cross_cache = cache
    return cache


class _Profile:
    """Profiled (RE)ML criterion for one design and one response."""

    def __init__(self, design: Design, y: np.ndarray, reml: bool = True):
        self.design = design
        self.reml = reml
        c = _cross(design)
        self.ZtZ, self.ZtZd, self.ZtX, self.XtX = (
            c["ZtZ"], c["ZtZ_dense"], c["ZtX"], c["XtX"])
        self.sparse = self.ZtZd is None
        self.set_response(y)

    def set_response(self, y: np.ndarray) -> None:
        y = np.asarray(y, dtype=float)
        self.y = y
        self.Zty = np.asarray(self.design.Z.T @ y).ravel()
        self.Xty = self.design.X.T @ y
        self.yty = float(y @ y)

    # Lambda is block diagonal with the template of each term repeated once
    # per level; products with it are done block by block.
    def _right(self, M: np.ndarray, Ts: list[np.ndarray]) -> np.ndarray:
        """M @ Lambda."""
        out = np.empty_like(M)
        for b, T in zip(self.design.blocks, Ts):
            sl = slice(b.offset, b.offset + b.size)
            sub = M[:, sl].reshape(M.shape[0], b.n_levels, b.k)
            out[:, sl] = (sub @ T).reshape(M.shape[0], b.size)
        return out

    def _left_t(self, M: np.ndarray, Ts: list[np.ndarray]) -> np.ndarray:
        """Lambda' @ M."""
        return self._right(M.T, Ts).T

    def _lambda_sparse(self, Ts: list[np.ndarray]) -> sp.csc_matrix:
        return sp.block_diag(
            [sp.kron(sp.identity(b.n_levels), sp.csc_matrix(T))
             for b, T in zip(self.design.blocks, Ts)],
            format="csc",
        )

    def solve(self, theta: np.ndarray) -> dict:
        """Penalized least squares solution for a given theta.

        With M = Lambda' Z'Z Lambda + I, the fixed effects solve
        (X'X - A' M^-1 A) beta = X'y - A' M^-1 a, where A = Lambda' Z'X and
        a = Lambda' Z'y, and u = M^-1 (a - A beta).
        """
        d = self.design
        Ts = d.templates(theta)
        A = self._left_t(self.ZtX, Ts)
        a = self._left_t(self.Zty[:, None], Ts).ravel()
        rhs = np.column_stack([A, a])
        if not self.sparse:
            M = self._left_t(self._right(self.ZtZd, Ts), Ts) + np.eye(d.q)
            L = la.cholesky(M, lower=True, check_finite=False)
            ldM = 2.0 * np.sum(np.log(np.diag(L)))
            W = la.cho_solve((L, True), rhs, check_finite=False)
        else:
            Lam = self._lambda_sparse(Ts)
            M = (Lam.T @ self.ZtZ @ Lam + sp.identity(d.q, format="csc")).tocsc()
            lu = spla.splu(M, permc_spec="MMD_AT_PLUS_A",
                           diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
            ldM = float(np.sum(np.log(np.abs(lu.U.diagonal()))))
            W = lu.solve(rhs)
        WA, Wa = W[:, :-1], W[:, -1]
        RXtRX = self.XtX - A.T @ WA
        RX = la.cholesky(RXtRX, lower=False, check_finite=False)
        cb = la.solve_triangular(
            RX, self.Xty - A.T @ Wa, trans="T", lower=False, check_finite=False
        )
        beta = la.solve_triangular(RX, cb, lower=False, check_finite=False)
        u = Wa - WA @ beta
        pwrss = self.yty - a @ Wa - cb @ cb
        return dict(ldM=ldM, RX=RX, beta=beta, u=u, pwrss=max(pwrss, 1e-300),
                    Ts=Ts)

    def deviance(self, theta: np.ndarray) -> float:
        try:
            s = self.solve(theta)
        except (la.LinAlgError, RuntimeError, ValueError):
            return np.inf
        n, p = self.design.n, self.design.p
        ldL = s["ldM"]
        if self.reml:
            ldRX = 2.0 * np.sum(np.log(np.abs(np.diag(s["RX"]))))
            nmp = n - p
            return ldL + ldRX + nmp * (1.0 + np.log(2.0 * np.pi * s["pwrss"] / nmp))
        return ldL + n * (1.0 + np.log(2.0 * np.pi * s["pwrss"] / n))


# -------------------------------------------------------------------- results
@dataclass
class LMMResult:
    formula: str
    design: Design = field(repr=False)
    reml: bool
    theta: np.ndarray
    beta: np.ndarray
    sigma: float
    vcov_beta: np.ndarray
    criterion: float  # REML criterion or deviance (-2 log-likelihood)
    u: np.ndarray = field(repr=False)
    y: np.ndarray = field(repr=False, default=None)
    data: pd.DataFrame | None = field(repr=False, default=None)
    converged: bool = True
    singular: bool = False
    n_evals: int = 0
    message: str = ""

    @property
    def fixef(self) -> pd.Series:
        return pd.Series(self.beta, index=self.design.x_names)

    @property
    def se(self) -> pd.Series:
        return pd.Series(np.sqrt(np.diag(self.vcov_beta)), index=self.design.x_names)

    @property
    def tvalues(self) -> pd.Series:
        return self.fixef / self.se

    def vcov(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.vcov_beta, index=self.design.x_names, columns=self.design.x_names
        )

    @property
    def loglik(self) -> float:
        return -0.5 * self.criterion

    def varcorr(self) -> pd.DataFrame:
        """Standard deviations and correlations of the random effects."""
        rows = []
        for b, T in zip(self.design.blocks, self.design.templates(self.theta)):
            S = self.sigma**2 * (T @ T.T)
            sd = np.sqrt(np.diag(S))
            for i, c in enumerate(b.columns):
                rows.append(
                    dict(group=b.term.group, term=c, sd=sd[i], variance=sd[i] ** 2)
                )
            for i in range(b.k):
                for j in range(i):
                    r = S[i, j] / (sd[i] * sd[j]) if sd[i] > 0 and sd[j] > 0 else np.nan
                    rows.append(
                        dict(group=b.term.group, term=f"cor({b.columns[j]},{b.columns[i]})",
                             sd=np.nan, variance=np.nan, cor=r)
                    )
        rows.append(dict(group="Residual", term="", sd=self.sigma, variance=self.sigma**2))
        return pd.DataFrame(rows)

    def ranef(self) -> dict[str, pd.DataFrame]:
        """Conditional modes of the random effects, one table per term."""
        out = {}
        b_all = _lambda_u(self.design, self.design.templates(self.theta), self.u)
        for b in self.design.blocks:
            vals = b_all[b.offset : b.offset + b.size].reshape(b.n_levels, b.k)
            out[b.term.label] = pd.DataFrame(vals, index=b.levels, columns=b.columns)
        return out

    def predict(self, newdata: pd.DataFrame | None = None,
                include_random: bool | list[str] = True) -> np.ndarray:
        """Predictions for the data of the fit or for new data.

        ``include_random`` adds the conditional modes of the random effects:
        all of them (``True``), none (``False``) or those of the listed terms
        (labels as ``"(1 | participant)"``). Levels not seen in the fit
        contribute zero.
        """
        d = self.design
        if include_random is True:
            chosen = {b.term.label for b in d.blocks}
        elif include_random is False or include_random is None:
            chosen = set()
        else:
            chosen = set(include_random)
        b_all = _lambda_u(d, d.templates(self.theta), self.u)
        if newdata is None:
            eta = d.X @ self.beta
            for b in d.blocks:
                if b.term.label in chosen:
                    sl = slice(b.offset, b.offset + b.size)
                    eta = eta + d.Z[:, sl] @ b_all[sl]
            return eta
        X = np.asarray(d.fixed_spec.get_model_matrix(newdata), dtype=float)
        eta = X @ self.beta
        for b in d.blocks:
            if b.term.label not in chosen:
                continue
            tab = b_all[b.offset : b.offset + b.size].reshape(b.n_levels, b.k)
            Xt = np.asarray(b.spec.get_model_matrix(newdata), dtype=float)
            if b.term.group in newdata.columns:
                g = newdata[b.term.group]
            else:
                g = join_columns(newdata, b.term.group.split(":"))
            idx = pd.Index(b.levels).get_indexer(g)
            coef = np.where(idx[:, None] >= 0, tab[idx], 0.0)
            eta = eta + np.sum(Xt * coef, axis=1)
        return eta

    def residuals(self) -> np.ndarray:
        return self.y - self.predict()

    def refit(self, y: np.ndarray, warn: bool = True) -> "LMMResult":
        """Refit the same design to a new response, starting from this fit."""
        data = None
        if self.data is not None:
            data = self.data.copy()
            data[self.design.parsed.response] = y
        return fit_design(self.design, y, reml=self.reml, start=self.theta,
                          formula=self.formula, data=data, warn=warn)

    def refit_data(self, data: pd.DataFrame, warn: bool = True) -> "LMMResult":
        """Refit to data with the same rows and random-effects structure but
        new values of fixed-effect variables (e.g. a relabelled condition)."""
        design = self.design.with_fixed_data(data)
        y = np.asarray(data[self.design.parsed.response], dtype=float)
        return fit_design(design, y, reml=self.reml, start=self.theta,
                          formula=self.formula, data=data, warn=warn)

    def _format_varcorr(self) -> str:
        lines = [f" {'Groups':<14}{'Name':<22}{'Std.Dev.':>9}  Corr"]
        for b, T in zip(self.design.blocks, self.design.templates(self.theta)):
            S = self.sigma**2 * (T @ T.T)
            sd = np.sqrt(np.diag(S))
            for i, c in enumerate(b.columns):
                cors = " ".join(
                    f"{S[i, j] / (sd[i] * sd[j]):+.2f}" if sd[i] > 0 and sd[j] > 0 else "  NA"
                    for j in range(i))
                lines.append(f" {(b.term.group if i == 0 else ''):<14}{c:<22}{sd[i]:>9.4f}  {cors}")
        lines.append(f" {'Residual':<14}{'':<22}{self.sigma:>9.4f}")
        return "\n".join(lines)

    def wald_chi2(self, columns: list[str]) -> float:
        """Wald chi-square of a set of fixed-effect coefficients."""
        idx = [self.design.x_names.index(c) for c in columns]
        b = self.beta[idx]
        V = self.vcov_beta[np.ix_(idx, idx)]
        return float(b @ np.linalg.solve(V, b))

    def __repr__(self) -> str:  # pragma: no cover - display only
        crit = "REML criterion" if self.reml else "deviance"
        tab = pd.DataFrame({"Estimate": self.fixef, "Std. Error": self.se,
                            "t value": self.tvalues})
        return (
            f"Linear mixed model fit by {'REML' if self.reml else 'ML'}\n"
            f"Formula: {self.formula}\n{crit}: {self.criterion:.4f}\n\n"
            f"Random effects:\n{self._format_varcorr()}\n\n"
            f"Fixed effects:\n{tab.to_string()}\n"
            f"n = {self.design.n}{'; singular fit' if self.singular else ''}"
            f"{'' if self.converged else '; NOT CONVERGED: ' + self.message}"
        )


# ------------------------------------------------------------------------ fit
def _optimize(prof: _Profile, start: np.ndarray, lower: np.ndarray):
    bounds = [(lo if np.isfinite(lo) else None, None) for lo in lower]
    res = opt.minimize(
        prof.deviance,
        start,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(ftol=1e-14, gtol=1e-9, maxiter=5000),
    )
    # Polish with a derivative-free search near the solution: the criterion
    # can be flat in some directions and the finite-difference gradient of
    # L-BFGS-B stops a little early there.
    x = np.clip(res.x, np.where(np.isfinite(lower), lower, -np.inf), None)
    res2 = opt.minimize(
        prof.deviance,
        x,
        method="Powell",
        bounds=bounds,
        options=dict(xtol=1e-10, ftol=1e-14, maxfev=20000),
    )
    best = res2 if res2.fun <= res.fun else res
    # L-BFGS-B stops with "ABNORMAL" when it starts at the optimum (e.g. a
    # warm-started refit); convergence of either search is enough, since the
    # second one starts where the first stopped.
    best.success = bool(res.success or res2.success)
    return best, res.nfev + res2.nfev


def fit_design(
    design: Design,
    y: np.ndarray,
    reml: bool = True,
    start: np.ndarray | None = None,
    formula: str = "",
    data: pd.DataFrame | None = None,
    warn: bool = True,
) -> LMMResult:
    prof = _Profile(design, y, reml=reml)
    lower = design.theta_lower()
    st = design.theta_start() if start is None else np.asarray(start, float)
    best, nfev = _optimize(prof, st, lower)
    theta = np.where((lower == 0) & (best.x < 1e-8), 0.0, best.x)
    s = prof.solve(theta)
    n, p = design.n, design.p
    resid = y - design.X @ s["beta"] - design.Z @ _lambda_u(design, s["Ts"], s["u"])
    pwrss = float(resid @ resid + s["u"] @ s["u"])
    sigma2 = pwrss / (n - p if reml else n)
    RXinv = la.solve_triangular(s["RX"], np.eye(p), lower=False)
    vcov = sigma2 * RXinv @ RXinv.T
    singular = bool(np.any((lower == 0) & (theta < 1e-4)))
    if warn and not (best.success and np.isfinite(best.fun)):
        warnings.warn(f"The optimizer did not converge: {best.message}",
                      ConvergenceWarning, stacklevel=3)
    return LMMResult(
        formula=formula,
        design=design,
        reml=reml,
        theta=theta,
        beta=s["beta"],
        sigma=float(np.sqrt(sigma2)),
        vcov_beta=vcov,
        criterion=float(prof.deviance(theta)),
        u=s["u"],
        y=np.asarray(y, dtype=float),
        data=data,
        converged=bool(best.success) and bool(np.isfinite(best.fun)),
        singular=singular,
        n_evals=nfev,
        message=str(best.message),
    )


def _lambda_u(design: Design, Ts: list[np.ndarray], u: np.ndarray) -> np.ndarray:
    b_ = np.empty_like(u)
    for b, T in zip(design.blocks, Ts):
        sl = slice(b.offset, b.offset + b.size)
        b_[sl] = (u[sl].reshape(b.n_levels, b.k) @ T.T).ravel()
    return b_


def lmer(
    formula: str,
    data: pd.DataFrame,
    reml: bool = True,
    start: np.ndarray | None = None,
) -> LMMResult:
    """Fit a linear mixed-effects model with lme4 formula syntax.

    Parameters
    ----------
    formula : str
        e.g. ``"y ~ condition * time + (1 + condition | participant)"``.
    data : pandas.DataFrame
    reml : bool
        Restricted maximum likelihood (default) or maximum likelihood.
    start : array, optional
        Starting values of ``theta`` (e.g. from a previous fit).
    """
    design = build_design(formula, data)
    used = data.iloc[design.rows].reset_index(drop=True)
    y = np.asarray(used[design.parsed.response], dtype=float)
    return fit_design(design, y, reml=reml, start=start, formula=formula,
                      data=used)
