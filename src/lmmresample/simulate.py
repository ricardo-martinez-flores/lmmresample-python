"""Simulated trial-structured time series (``sim_blocks``), as in the R
package: participants, trials and samples with a pupil-like response curve,
AR(1) residuals within trials, and optional condition and group effects."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _response_curve(n_t: int) -> np.ndarray:
    x = np.linspace(0, 1, n_t)
    shape = x**3 * np.exp(-6 * x)
    return shape / shape.max() if shape.max() > 0 else shape


def _effect_weight(time: np.ndarray, onset: float) -> np.ndarray:
    if onset <= 0:
        return np.ones_like(time)
    span = time.max() - time.min()
    scale = span / 20 if span > 0 else 1
    return 1 / (1 + np.exp(-(time - onset) / scale))


def _ar1_matrix(n_t, n_series, phi, sd, df, rng):
    if np.isfinite(df):
        z = rng.standard_t(df, size=(n_t, n_series)) * np.sqrt((df - 2) / df)
    else:
        z = rng.standard_normal((n_t, n_series))
    e = z.copy()
    if n_t > 1 and phi > 0:
        innov = np.sqrt(1 - phi**2)
        for t in range(1, n_t):
            e[t] = phi * e[t - 1] + innov * z[t]
    return sd * e


def sim_blocks(
    design: str = "within",
    level: str = "timeseries",
    n_participants: int = 30,
    n_trials: int | list[int] = 40,
    n_time: int = 100,
    sampling_rate: float = 50,
    effect_condition: float = 0,
    effect_group: float = 0,
    effect_interaction: float = 0,
    sd_participant: float = 1,
    sd_slope: float = 0,
    sd_trial: float = 0.5,
    sd_residual: float = 1,
    ar1: float = 0.9,
    prop_condition: float = 0.5,
    effect_onset: float = 0,
    ar1_trials: float = 0,
    residual_df: float = np.inf,
    seed: int | None = None,
) -> pd.DataFrame:
    """Simulate a trial-structured data set.

    ``design`` is ``"within"`` (condition varies across trials), ``"between"``
    (group varies across participants) or ``"mixed"``; ``level`` returns the
    full time series, one row per trial (mean and peak) or one row per
    participant and cell. The parameters are those of ``sim_blocks()`` in the
    R package; the random numbers differ between the two languages.
    """
    if design not in ("within", "between", "mixed"):
        raise ValueError("`design` must be 'within', 'between' or 'mixed'.")
    if level not in ("timeseries", "trial", "participant"):
        raise ValueError("`level` must be 'timeseries', 'trial' or 'participant'.")
    if not 0 <= ar1 < 1 or not 0 <= ar1_trials < 1:
        raise ValueError("`ar1` and `ar1_trials` must be in [0, 1).")
    if not 0 < prop_condition < 1:
        raise ValueError("`prop_condition` must be between 0 and 1.")
    rng = np.random.default_rng(seed)
    has_cond = design in ("within", "mixed")
    has_group = design in ("between", "mixed")
    n_p = n_participants
    k = np.resize(np.asarray(n_trials, dtype=int), n_p)
    if has_cond and np.any(k < 2):
        raise ValueError("`n_trials` must be at least 2 with a condition factor.")
    if has_cond and prop_condition == 0.5 and np.any(k % 2):
        raise ValueError("`n_trials` must be even with balanced conditions.")
    n_tr, n_t = int(k.sum()), n_time
    pw, tw = len(str(n_p)), len(str(k.max()))
    participant = np.array([f"p{i + 1:0{pw}d}" for i in range(n_p)])

    group01 = rng.permutation(np.resize([0, 1], n_p)) if has_group else np.zeros(n_p, int)
    b0 = rng.normal(0, sd_participant, n_p)
    b1 = rng.normal(0, sd_slope, n_p) if has_cond else np.zeros(n_p)
    trial_p = np.repeat(np.arange(n_p), k)
    trial_index = np.concatenate([np.arange(1, kk + 1) for kk in k])
    if has_cond:
        cond01 = np.concatenate([
            rng.permutation(np.repeat([0, 1], [kk - min(max(round(kk * prop_condition), 1), kk - 1),
                                               min(max(round(kk * prop_condition), 1), kk - 1)]))
            for kk in k])
    else:
        cond01 = np.zeros(n_tr, int)
    u = rng.standard_normal(n_tr)
    if ar1_trials > 0:
        starts = np.concatenate([[0], np.cumsum(k)[:-1]])
        innov = np.sqrt(1 - ar1_trials**2)
        is_start = np.zeros(n_tr, bool)
        is_start[starts] = True
        for i in range(n_tr):
            if not is_start[i]:
                u[i] = ar1_trials * u[i - 1] + innov * u[i]
    u = sd_trial * u
    trial_mean = effect_group * group01[trial_p] + b0[trial_p] + u
    trial_effect = (effect_condition * cond01 + effect_interaction * cond01 * group01[trial_p]
                    + b1[trial_p] * cond01)
    time = np.arange(n_t) / sampling_rate
    curve = _response_curve(n_t)
    weight = _effect_weight(time, effect_onset)
    resid = _ar1_matrix(n_t, n_tr, ar1, sd_residual, residual_df, rng)
    y = (resid + curve[:, None] + trial_mean[None, :]
         + trial_effect[None, :] * weight[:, None]).T.ravel()
    row_trial = np.repeat(np.arange(n_tr), n_t)
    trial_ids = np.array([f"{participant[p]}_t{i:0{tw}d}" for p, i in zip(trial_p, trial_index)])
    out = pd.DataFrame({
        "participant": pd.Categorical(participant[trial_p[row_trial]], categories=participant),
        "trial": pd.Categorical(trial_ids[row_trial], categories=trial_ids),
        "trial_index": trial_index[row_trial],
        "time": np.tile(time, n_tr),
        "y": y,
    })
    if has_group:
        out.insert(1, "group", pd.Categorical(
            np.array(["control", "treatment"])[group01[trial_p[row_trial]]],
            categories=["control", "treatment"]))
    if has_cond:
        out.insert(out.columns.get_loc("time"), "condition", pd.Categorical(
            np.array(["A", "B"])[cond01[row_trial]], categories=["A", "B"]))
    if level == "timeseries":
        return out
    keys = ["participant"] + (["group"] if has_group else []) + ["trial", "trial_index"] \
        + (["condition"] if has_cond else [])
    g = out.groupby("trial", observed=True, sort=False)
    trials = g[keys].first().reset_index(drop=True)
    trials["y"] = g["y"].mean().to_numpy()
    trials["peak"] = g["y"].max().to_numpy()
    if level == "trial":
        return trials
    by = ["participant"] + (["group"] if has_group else []) + (["condition"] if has_cond else [])
    return trials.groupby(by, observed=True)[["y", "peak"]].mean().reset_index()
