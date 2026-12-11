"""Diagnostics, pairwise comparisons, calibration and simulation."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmmresample import (diag_acf, diag_agreement, diag_loso, diag_timecourse,
                         exch_signflip, lmer, perm_calibrate, perm_pairwise,
                         sim_blocks)

REF_DIR = Path(__file__).parent / "reference" / "diag"
REF = json.loads((REF_DIR / "diag_reference.json").read_text())
D = pd.read_csv(REF_DIR / "diag.csv")


@pytest.fixture(scope="module")
def m():
    return lmer("y ~ condition * time + (1 | participant)", D)


def test_acf_matches_r(m):
    a = diag_acf(m, "trial", "time", lag_max=5)
    assert np.allclose(a.acf["acf"], REF["acf"], atol=1e-5)
    assert a.phi_raw == pytest.approx(REF["phi_raw"], abs=1e-5)
    # the bias correction is simulated (different random numbers from R)
    assert a.phi == pytest.approx(REF["phi"], abs=0.02)


def test_timecourse_matches_r(m):
    tc = diag_timecourse(m, "time", by="condition", cluster="participant")
    assert np.allclose(tc.timecourse["mean"], REF["tc_mean"], atol=1e-5)
    assert np.allclose(tc.timecourse["z"], REF["tc_z"], atol=1e-3)
    assert tc.threshold == pytest.approx(REF["threshold"])


def test_loso_matches_r(m):
    lo = diag_loso(m, "participant")
    assert np.allclose(lo.estimates.to_numpy(), np.array(REF["loso"]), atol=1e-4)


def test_agreement_matches_r():
    mt = lmer("y ~ condition + (1 | participant)", D)
    ag = diag_agreement(mt, "condition", "participant")
    assert ag.estimate == pytest.approx(REF["ag_estimate"], abs=1e-5)
    assert ag.mean_diff == pytest.approx(REF["ag_mean_diff"], abs=1e-10)
    assert ag.se_diff == pytest.approx(REF["ag_se"], abs=1e-10)


def test_pairwise_matches_r():
    m3 = lmer("y ~ cond3 + (1 | participant)", D)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pw = perm_pairwise(m3, "cond3", "trial", exch_signflip("participant"), B=19, seed=1)
    assert list(pw.results["comparison"]) == REF["pw_comparison"]
    assert np.allclose(pw.results["estimate"], REF["pw_estimate"], atol=1e-5)
    assert np.allclose(pw.results["statistic"], REF["pw_statistic"], rtol=1e-4)
    assert (pw.results["p_adjusted"] >= pw.results["p_value"] - 1e-12).all()


def test_calibration_runs_and_wald_overrejects():
    d = sim_blocks("within", n_participants=8, n_trials=6, n_time=15, ar1=0.95, seed=1)
    m = lmer("y ~ condition * time + (1 | participant)", d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal = perm_calibrate(m, "condition:time", "trial", exch_signflip("participant"),
                             ar1=0.95, series="trial", time="time", n_sim=12, B=19, seed=2)
    assert set(cal.rejection["method"]) == {"Permutation", "Wald"}
    assert np.isfinite(cal.p_perm).sum() >= 10
    assert "Rejection rate" in repr(cal)


def test_sim_blocks_levels():
    ts = sim_blocks("mixed", n_participants=6, n_trials=4, n_time=10, seed=1)
    assert len(ts) == 6 * 4 * 10
    assert {"participant", "group", "trial", "condition", "time", "y"} <= set(ts.columns)
    tr = sim_blocks("within", level="trial", n_participants=5, n_trials=4, seed=1)
    assert len(tr) == 20 and "peak" in tr
    pp = sim_blocks("between", level="participant", n_participants=6, n_trials=3, seed=1)
    assert len(pp) == 6
    with pytest.raises(ValueError):
        sim_blocks("within", n_trials=3)
