import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmmresample import exch_free, exch_signflip, exch_within, lmer, perm_test

REF_DIR = Path(__file__).parent / "reference" / "perm"


@pytest.fixture(scope="module")
def tc():
    d = pd.read_csv(REF_DIR / "fl_signflip.csv")
    return d, lmer("y ~ condition * time + (1 | participant)", d)


def test_parallel_equals_serial(tc):
    d, m = tc
    a = perm_test(m, "condition:time", "trial", exch_signflip("participant"),
                  B=20, seed=3)
    b = perm_test(m, "condition:time", "trial", exch_signflip("participant"),
                  B=20, seed=3, n_jobs=2)
    assert np.allclose(a.null, b.null)
    assert a.p_value == b.p_value


def test_sequential_stopping(tc):
    d, m = tc
    full = perm_test(m, "condition:time", "trial", exch_signflip("participant"),
                     B=200, seed=1)
    seq = perm_test(m, "condition:time", "trial", exch_signflip("participant"),
                    B=200, seed=1, sequential=5)
    n = len(seq.null)
    assert np.allclose(seq.null, full.null[:n])
    if seq.stopped_early:
        assert seq.p_value == pytest.approx(5 / n)


def test_relabel_and_errors():
    d = pd.read_csv(REF_DIR / "relabel_interaction.csv")
    m = lmer("y ~ cond * bio + (1 | participant)", d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = perm_test(m, "cond:bio", "participant", exch_free(),
                      method="relabel", B=9, seed=1)
    assert r.variable == "bio" and r.method == "relabel"
    assert "Relabels" in repr(r)
    with pytest.raises(ValueError, match="not a fixed-effect term"):
        perm_test(m, "foo", "participant", exch_free(), B=9)
    with pytest.raises(ValueError, match="higher-order"):
        perm_test(lmer("y ~ condition * time + (1 | participant)", d), "condition",
                  "trial", exch_signflip("participant"), B=9)
    with pytest.raises(ValueError, match="time"):
        perm_test(lmer("y ~ condition * time + (1 | participant)", d),
                  "condition:time", "trial", exch_within("participant"), B=9)
