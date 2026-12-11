"""perm_test() reproduces the R package when given the same permutations."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmmresample import Exchange, lmer, perm_test

REF_DIR = Path(__file__).parent / "reference" / "perm"
REF = json.loads((REF_DIR / "perm_reference.json").read_text())


def _draws(r, model, test_unit):
    d = np.array(r["draws"])
    if r["draw_kind"] == "signs":
        return d.astype(int)
    if r["draw_kind"] == "units":
        return d.astype(int) - 1
    return d  # values; mapped to codes below


@pytest.mark.parametrize("name", sorted(REF))
def test_same_permutations_same_statistics(name):
    # R's NULL is written as {} by jsonlite
    r = {k: (None if v == {} or v == [] else v) for k, v in REF[name].items()}
    d = pd.read_csv(REF_DIR / f"{name}.csv")
    m = lmer(r["formula"], d)
    ex = r["exchange"]
    exchange = Exchange(ex["type"], ex.get("block") or None)
    kw = dict(unit=r["unit"], exchange=exchange, method=r["method"],
              time=r.get("time"), variable=r.get("variable") if r["method"] == "relabel" else None,
              covariates=r.get("covariates"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = _draws(r, m, r["unit"])
        if r["draw_kind"] == "values":
            # Map R's relabelled values to this implementation's codes
            from lmmresample.engines import RelabelEngine
            from lmmresample.perm import smith_adjust
            mm = smith_adjust(m, r["variable"], r["covariates"], r["unit"]) if r.get("covariates") else m
            eng = RelabelEngine(mm, r["variable"], r["unit"], exchange)
            lookup = {str(v): i for i, v in enumerate(eng.distinct)}
            if r.get("covariates"):
                # residualised values: match numerically
                dist = np.asarray(eng.distinct, dtype=float)
                draws = np.vectorize(lambda v: int(np.argmin(np.abs(dist - float(v)))))(draws)
            else:
                draws = np.vectorize(lambda v: lookup[str(v)])(draws)
        res = perm_test(m, r["term"], draws=draws, **kw)
    assert res.method == r["method"]
    assert res.statistic == pytest.approx(r["statistic"], rel=1e-5, abs=1e-6)
    null_r = np.array(r["null"], dtype=float)
    # lme4's refits stop at a looser optimizer tolerance than this fitter;
    # with random slopes the statistics then differ in the 4th digit
    assert np.allclose(res.null, null_r, rtol=1e-3, atol=1e-4)
    assert res.p_value == pytest.approx(r["p"])
