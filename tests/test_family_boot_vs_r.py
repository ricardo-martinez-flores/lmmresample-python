"""perm_maxt() and boot_ci() reproduce the R package with the same draws."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmmresample import (boot_ci, exch_free, exch_signflip, lmer, perm_maxt,
                         perm_spec)

REF_DIR = Path(__file__).parent / "reference" / "family"
REF = json.loads((REF_DIR / "family_reference.json").read_text())
D = pd.read_csv(REF_DIR / "family.csv")

def num(x):
    """Numeric array from jsonlite output, where R's NA is the string "NA"."""
    return np.array([[np.nan if v in ("NA", None) else v for v in row] for row in x]
                    if isinstance(x[0], list) else
                    [np.nan if v in ("NA", None) else v for v in x], dtype=float)


# lme4 refits stop at a looser tolerance than this fitter
RTOL, ATOL = 1e-3, 1e-4


@pytest.fixture(scope="module")
def models():
    m1 = lmer("y ~ cond * time_c * bio + (1 | participant)", D)
    m2 = lmer("y2 ~ cond * bio + (1 | participant)", D)
    return m1, m2


def test_maxt_relabel_minp(models):
    m1, m2 = models
    r = REF["maxt_relabel"]
    from lmmresample.engines import RelabelEngine
    eng = RelabelEngine(m1, "bio", "participant", exch_free())
    dist = np.asarray(eng.distinct, dtype=float)
    draws = np.vectorize(lambda v: int(np.argmin(np.abs(dist - float(v)))))(np.array(r["draws"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = perm_maxt(
            {"a": perm_spec(m1, ["bio", "cond:bio", "cond:time_c:bio"]),
             "b": perm_spec(m2, "cond:bio"),
             "c": perm_spec(m2, "bio", family=False)},
            unit="participant", exchange=exch_free(), method="relabel",
            combine="min-p", draws=draws)
    assert np.allclose(res.results.statistic, r["statistic"], rtol=1e-5)
    assert np.allclose(res.null, num(r["null"]), rtol=RTOL, atol=ATOL)
    assert np.allclose(res.results.p_value, r["p"])
    adj = num(r["p_adj"])
    assert np.allclose(res.results.p_adjusted, adj, equal_nan=True)


def test_maxt_freedman_lane(models):
    m1, m2 = models
    r = REF["maxt_fl"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = perm_maxt({"a": perm_spec(m1, "cond:time_c"), "b": perm_spec(m2, "cond")},
                        unit="trial", exchange=exch_signflip("participant"),
                        method="freedman-lane", draws=np.array(r["draws"]))
    assert np.allclose(res.results.statistic, r["statistic"], rtol=1e-5)
    assert np.allclose(res.null, num(r["null"]), rtol=RTOL, atol=ATOL)
    assert np.allclose(res.results.p_adjusted, r["p_adj"])


@pytest.mark.parametrize("kind", ["boot_case_expanded", "boot_case_bca",
                                  "boot_wild_percentile"])
def test_boot(kind):
    r = REF[kind]
    m = lmer("y ~ cond * time_c + (1 + cond | participant)", D)
    draws = np.array(r["draws"])
    if r["resample"] == "case":
        draws = draws - 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bt = boot_ci(m, "participant", resample=r["resample"], ci=r["ci"], draws=draws)
    assert np.allclose(bt.boot, num(r["boot"]), rtol=RTOL, atol=ATOL)
    assert np.allclose(bt.intervals.conf_low, r["low"], rtol=RTOL, atol=ATOL)
    assert np.allclose(bt.intervals.conf_high, r["high"], rtol=RTOL, atol=ATOL)
