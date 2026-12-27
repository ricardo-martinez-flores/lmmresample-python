import warnings

import numpy as np
import pytest

from lmmresample import sim_blocks


def test_sessions_nest_trials():
    d = sim_blocks("mixed", level="trial", n_participants=6, n_sessions=3,
                   n_trials=4, n_time=5, seed=1)
    assert list(d["session"].cat.categories) == ["s1", "s2", "s3"]
    assert len(d) == 6 * 3 * 4
    assert (d.groupby(["participant", "session"], observed=True).size() == 4).all()
    assert (d.groupby(["participant", "session", "condition"], observed=True).size() == 2).all()
    assert d["trial"].is_unique and d["trial_index"].max() == 4
    p = sim_blocks("mixed", level="participant", n_participants=6, n_sessions=3,
                   n_trials=4, n_time=5, seed=1)
    assert len(p) == 6 * 3 * 2
    assert "session" not in sim_blocks(n_participants=4, n_trials=2, n_time=2, seed=1)


def test_session_sd():
    d = sim_blocks("within", level="trial", n_participants=200, n_sessions=4,
                   n_trials=20, n_time=5, sd_participant=0, sd_trial=0,
                   sd_residual=0.1, ar1=0, sd_session=0.7, seed=2)
    m = d.groupby(["participant", "session"], observed=True)["y"].mean()
    assert m.std() == pytest.approx(0.7, rel=0.1)


def test_heterogeneous_group_effect():
    d = sim_blocks("between", level="participant", n_participants=2000, n_trials=2,
                   n_time=2, sd_participant=0.5, sd_trial=0, sd_residual=0.01, ar1=0,
                   effect_group=1, sd_group=1.2, seed=3)
    g = d.groupby("group", observed=True)["y"]
    assert g.mean()["treatment"] - g.mean()["control"] == pytest.approx(1, abs=0.1)
    assert g.std()["treatment"] == pytest.approx(np.hypot(0.5, 1.2), rel=0.06)
    assert g.std()["control"] == pytest.approx(0.5, rel=0.06)


def test_defaults_unchanged_and_common_random_numbers():
    kw = dict(level="trial", seed=5, n_participants=6, n_trials=4, n_time=5)
    a = sim_blocks("mixed", **kw)
    b = sim_blocks("mixed", n_sessions=1, sd_group=0, **kw)
    assert np.array_equal(a["y"], b["y"])
    c = sim_blocks("mixed", sd_group=1, **kw)
    diff = (c["y"] - a["y"]).groupby(c["participant"], observed=True).agg(np.ptp)
    assert (diff < 1e-12).all()
    ctrl = (c["group"] == "control").to_numpy()
    assert np.array_equal(c["y"][ctrl], a["y"][ctrl])


def test_ignored_arguments_warn():
    with pytest.warns(UserWarning, match="sd_group"):
        sim_blocks("within", sd_group=1, n_participants=4, n_trials=2, n_time=2, seed=1)
    with pytest.warns(UserWarning, match="sd_session"):
        sim_blocks("within", sd_session=1, n_participants=4, n_trials=2, n_time=2, seed=1)


def test_effect_from_session_baseline():
    kw = dict(level="trial", n_participants=8, n_sessions=3, n_trials=4, n_time=5,
              sd_session=0.3, seed=6)
    eff = dict(effect_group=2, sd_group=1, effect_interaction=1)
    a = sim_blocks("mixed", **kw, **eff)
    b = sim_blocks("mixed", effect_from_session=2, **kw, **eff)
    n0 = sim_blocks("mixed", **kw)
    s1 = (b["session"] == "s1").to_numpy()
    assert np.allclose(b["y"][s1], n0["y"][s1])
    assert np.allclose(b["y"][~s1], a["y"][~s1])
    assert np.array_equal(a["y"], sim_blocks("mixed", effect_from_session=1, **kw, **eff)["y"])
    with pytest.raises(ValueError, match="effect_from_session"):
        sim_blocks("mixed", effect_from_session=4, **kw)


def test_pre_post_recovered():
    d = sim_blocks("between", level="participant", n_participants=400, n_sessions=2,
                   n_trials=4, n_time=5, effect_group=0.5, effect_from_session=2, seed=7)
    m = d.groupby(["group", "session"], observed=True)["y"].mean()
    assert m["treatment", "s1"] - m["control", "s1"] == pytest.approx(0, abs=0.25)
    did = (m["treatment", "s2"] - m["treatment", "s1"]) - (m["control", "s2"] - m["control", "s1"])
    assert did == pytest.approx(0.5, abs=0.15)
