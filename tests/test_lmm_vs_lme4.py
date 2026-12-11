"""The fitter reproduces lme4 (reference fits in tests/reference)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmmresample import lmer

REF_DIR = Path(__file__).parent / "reference"
REF = json.loads((REF_DIR / "reference.json").read_text())


@pytest.mark.parametrize("name", sorted(REF))
def test_matches_lme4(name):
    r = REF[name]
    d = pd.read_csv(REF_DIR / f"{name}.csv")
    m = lmer(r["formula"], d, reml=r["REML"])
    se = np.array(r["se"])
    # The criterion is minimised at least as well as lme4 does
    assert m.criterion <= r["criterion"] + 1e-6
    assert m.criterion == pytest.approx(r["criterion"], abs=1e-6)
    assert np.max(np.abs(m.beta - np.array(r["beta"])) / se) < 1e-4
    assert np.max(np.abs(m.se.to_numpy() - se) / se) < 1e-4
    assert m.sigma == pytest.approx(r["sigma"], rel=1e-4)


def test_formula_parsing():
    from lmmresample import parse_formula

    p = parse_formula("y ~ a * b + (1 + a | g) + (1 | h/k)")
    assert p.fixed == "a * b"
    assert [t.group for t in p.random] == ["g", "h", "h:k"]
    p2 = parse_formula("y ~ x + (x || g)")
    assert [t.expr for t in p2.random] == ["1", "0 + x"]
    with pytest.raises(ValueError):
        parse_formula("y ~ x")


def test_sparse_path_matches_dense(monkeypatch):
    import lmmresample.lmm as L

    r = REF["crossed"]
    d = pd.read_csv(REF_DIR / "crossed.csv")
    dense = lmer(r["formula"], d)
    monkeypatch.setattr(L, "DENSE_MAX_Q", 0)
    sparse = lmer(r["formula"], d)
    assert sparse.criterion == pytest.approx(dense.criterion, abs=1e-8)
    assert np.allclose(sparse.beta, dense.beta, atol=1e-8)


def test_predict_refit_and_ranef():
    r = REF["sleep"]
    d = pd.read_csv(REF_DIR / "sleep.csv")
    m = lmer(r["formula"], d)
    # predictions on the fitted data equal predictions on the same data frame
    assert np.allclose(m.predict(), m.predict(d), atol=1e-10)
    assert np.allclose(m.predict(include_random=False),
                       m.predict(d, include_random=False))
    # unseen level: fixed part only
    new = d.iloc[:3].copy()
    new["Subject"] = 999
    assert np.allclose(m.predict(new), m.predict(new, include_random=False))
    re = m.ranef()["(Days | Subject)"]
    assert re.shape == (18, 2)
    # refit with the same response reproduces the fit
    m2 = m.refit(m.y)
    assert m2.criterion == pytest.approx(m.criterion, abs=1e-8)
    assert np.allclose(m2.beta, m.beta, atol=1e-8)
