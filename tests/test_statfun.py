"""Custom statistics (statfun) in perm_test() and perm_maxt()."""

import functools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmmresample import (exch_free, exch_signflip, lmer, perm_maxt, perm_spec,
                         perm_test)

REF_DIR = Path(__file__).parent / "reference" / "perm"


def coef_t(fit, name):
    i = fit.design.x_names.index(name)
    return fit.beta[i] / np.sqrt(fit.vcov_beta[i, i])


def late_effect(fit, from_time):
    # Condition effect on predicted values late in the trial
    d = fit.data
    late = d["time"] >= from_time
    pred = fit.predict()
    c = d["condition"].astype(str).to_numpy()
    lev = sorted(set(c))
    return pred[late & (c == lev[1])].mean() - pred[late & (c == lev[0])].mean()


def broken(fit):
    raise RuntimeError("not available")


@pytest.fixture(scope="module")
def tc():
    d = pd.read_csv(REF_DIR / "fl_signflip.csv")
    return d, lmer("y ~ condition * time + (1 | participant)", d)


@pytest.fixture(scope="module")
def rel():
    d = pd.read_csv(REF_DIR / "relabel_interaction.csv")
    return d, lmer("y ~ cond * bio + (1 | participant)", d)


def test_statfun_reproduces_wald_t(tc):
    d, m = tc
    term = "condition:time"
    coef = [n for n in m.design.x_names if ":" in n][0]
    ex = exch_signflip("participant")
    a = perm_test(m, term, "trial", ex, B=30, seed=4)
    b = perm_test(m, term, "trial", ex, B=30, seed=4,
                  statfun=functools.partial(coef_t, name=coef))
    assert np.allclose(a.null, b.null) and a.p_value == b.p_value
    assert b.stat_type == "custom" and b.coefs == ["coef_t"]
    assert "custom statistic `coef_t`" in repr(b)


def test_statfun_relabel_and_parallel(rel):
    d, m = rel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = functools.partial(coef_t, name="cond:bio")
        a = perm_test(m, "cond:bio", "participant", exch_free(), method="relabel",
                      B=20, seed=2, statfun=f)
        b = perm_test(m, "cond:bio", "participant", exch_free(), method="relabel",
                      B=20, seed=2, statfun=f, n_jobs=2)
        c = perm_test(m, "cond:bio", "participant", exch_free(), method="relabel",
                      B=20, seed=2)
    assert np.allclose(a.null, b.null)
    assert np.allclose(a.null, c.null)


def test_statfun_on_predictions(tc):
    d, m = tc
    r = perm_test(m, "condition:time", "trial", exch_signflip("participant"),
                  B=20, seed=1,
                  statfun=functools.partial(late_effect, from_time=d["time"].median()))
    assert np.isfinite(r.statistic) and r.B_used == 20


def test_failing_statfun(tc):
    d, m = tc
    with pytest.raises(ValueError, match="observed statistic"):
        perm_test(m, "condition:time", "trial", exch_signflip("participant"),
                  B=5, seed=1, statfun=broken)


def test_maxt_mixes_wald_and_custom(tc):
    d, m = tc
    coef = [n for n in m.design.x_names if ":" in n][0]
    ex = exch_signflip("participant")
    plain = perm_maxt({"wald": perm_spec(m, "condition:time")}, "trial", ex,
                      B=30, seed=5)
    res = perm_maxt({
        "wald": perm_spec(m, "condition:time"),
        "same_t": perm_spec(m, "condition:time",
                            statfun=functools.partial(coef_t, name=coef)),
        "late": perm_spec(m, "condition:time",
                          statfun=functools.partial(late_effect,
                                                    from_time=d["time"].median())),
    }, "trial", ex, B=30, seed=5, n_jobs=2)
    assert res.combine == "min-p"
    assert np.allclose(res.null[:, 0], res.null[:, 1])
    assert np.allclose(res.null[:, 0], plain.null[:, 0])
    tab = res.results.set_index("test")
    assert tab.loc["same_t", "stat"] == "|coef_t|"
    assert tab.loc["late", "coef"] == "late_effect"
    assert tab.loc["wald", "p_value"] == tab.loc["same_t", "p_value"]
    with pytest.raises(ValueError, match="max-t"):
        perm_maxt({"late": perm_spec(m, "condition:time", statfun=broken)},
                  "trial", ex, B=5, combine="max-t")


def test_statfun_errors(tc):
    d, m = tc
    with pytest.raises(ValueError, match="mutually exclusive"):
        perm_spec(m, "condition:time", coef="x", statfun=broken)
    with pytest.raises(ValueError, match="single term"):
        perm_spec(m, ["condition", "condition:time"], statfun=broken)
    with pytest.raises(ValueError, match="function"):
        perm_spec(m, "condition:time", statfun=3)
    with pytest.raises(ValueError, match="mutually exclusive"):
        perm_test(m, "condition:time", "trial", exch_signflip("participant"),
                  coef="x", statfun=broken)


# --------------------------------------------------------------- boot_ci
from lmmresample import boot_ci, sim_blocks  # noqa: E402


def coef_value(fit, name):
    return fit.beta[fit.design.x_names.index(name)]


def two_values(fit):
    return {"slope": coef_value(fit, "condition[T.B]"), "double": 2 * coef_value(fit, "condition[T.B]")}


@pytest.fixture(scope="module")
def boot_model():
    d = sim_blocks("within", level="trial", n_participants=10, n_trials=6,
                   effect_condition=0.5, seed=8)
    return lmer("y ~ condition + (1 | participant)", d)


@pytest.mark.parametrize("resample", ["case", "wild"])
def test_boot_statfun_reproduces_coefficients(boot_model, resample):
    m = boot_model
    a = boot_ci(m, "participant", resample=resample, terms=["condition[T.B]"], B=40, seed=3)
    b = boot_ci(m, "participant", resample=resample, B=40, seed=3,
                statfun=functools.partial(coef_value, name="condition[T.B]"))
    assert np.allclose(a.boot[:, 0], b.boot[:, 0], equal_nan=True)
    assert b.intervals["term"].tolist() == ["coef_value"]
    assert np.allclose(a.intervals[["conf_low", "conf_high"]].to_numpy(),
                       b.intervals[["conf_low", "conf_high"]].to_numpy())


def test_boot_statfun_named_values_bca_and_parallel(boot_model):
    m = boot_model
    r = boot_ci(m, "participant", ci="bca", B=30, seed=1, statfun=two_values)
    assert r.intervals["term"].tolist() == ["slope", "double"]
    iv = r.intervals.set_index("term")
    assert np.isclose(iv.loc["double", "conf_low"], 2 * iv.loc["slope", "conf_low"])
    p = boot_ci(m, "participant", B=30, seed=1, statfun=two_values, n_jobs=2)
    s = boot_ci(m, "participant", B=30, seed=1, statfun=two_values)
    assert np.allclose(p.boot, s.boot)


def test_boot_statfun_uses_refit_data(boot_model):
    m = boot_model

    def n_clusters(fit):
        return float(fit.data["participant"].nunique())
    r = boot_ci(m, "participant", B=10, seed=1, statfun=n_clusters, ci="percentile")
    assert np.all(r.boot[:, 0] == 10)


def test_boot_statfun_errors(boot_model):
    with pytest.raises(ValueError, match="mutually exclusive"):
        boot_ci(boot_model, "participant", terms=["condition[T.B]"], statfun=two_values, B=5)
    with pytest.raises(ValueError, match="failed on the fitted model"):
        boot_ci(boot_model, "participant", statfun=broken, B=5)
