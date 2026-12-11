from pathlib import Path

import numpy as np
import pandas as pd

from lmmresample import centred_ns, lmer
from lmmresample.splines import ns

REF = Path(__file__).parent / "reference"


def test_ns_matches_r():
    r = pd.read_csv(REF / "ns_r.csv")  # splines::ns(x, df = 4) in R
    b, _ = ns(r["x"].to_numpy(), df=4)
    assert np.abs(b - r.iloc[:, 1:].to_numpy()).max() < 1e-12


def test_centred_ns_in_formula():
    d = pd.read_csv(REF / "perm" / "fl_signflip.csv")
    d["cond"] = np.where(d["condition"] == "B", 0.5, -0.5)
    m = lmer("y ~ cond * centred_ns(time, 3) + (1 | participant)", d)
    cols = [c for c in m.design.x_names if c.startswith("centred_ns")]
    X = m.design.X[:, [m.design.x_names.index(c) for c in cols]]
    assert np.allclose(X.mean(axis=0), 0, atol=1e-12)
    # new data use the knots and centring of the fit
    assert np.allclose(m.predict(d.iloc[:5]), m.predict()[:5])
    # R: fixef(lmer(y ~ cond * centred_ns(time, 3) + (1 | participant)))
    assert m.fixef["cond"] == np.float64(m.fixef["cond"])
    assert abs(m.fixef["cond"] - 0.4848095) < 1e-6
