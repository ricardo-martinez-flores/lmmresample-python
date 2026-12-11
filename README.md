# lmmresample (Python)

[![PyPI](https://img.shields.io/pypi/v/lmmresample)](https://pypi.org/project/lmmresample/)
[![Python](https://img.shields.io/pypi/pyversions/lmmresample)](https://pypi.org/project/lmmresample/)
[![tests](https://github.com/ricardo-martinez-flores/lmmresample-python/actions/workflows/tests.yml/badge.svg)](https://github.com/ricardo-martinez-flores/lmmresample-python/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/ricardo-martinez-flores/lmmresample-python/blob/main/LICENSE)

Permutation tests and bootstrap confidence intervals for linear mixed models
of trial-structured physiological time series (pupillometry, eye movements,
electroencephalography (EEG), functional near-infrared spectroscopy (fNIRS),
heart rate). Python implementation of the R package
[lmmresample](https://CRAN.R-project.org/package=lmmresample).

Consecutive samples of a physiological signal are strongly autocorrelated,
so the Wald tests of a mixed model of the full time series overstate the
evidence. lmmresample keeps your model and replaces its inference: trials or
participants are resampled whole, so the dependence within them is carried
into the reference distribution without being modelled.

## Installation

```bash
pip install lmmresample
```

Requires Python 3.10 or later, with numpy, scipy, pandas, formulaic and
joblib.

## Example

```python
import numpy as np
from lmmresample import lmer, perm_test, boot_ci, exch_signflip, sim_blocks

d = sim_blocks("within", n_participants=20, n_trials=20, n_time=50,
               sampling_rate=25, effect_condition=0.3, ar1=0.95, seed=1)
d["cond"] = np.where(d["condition"] == "B", 0.5, -0.5)

m = lmer("y ~ cond * centred_ns(time, 4) + (1 + cond | participant)", d)
perm_test(m, "cond:centred_ns(time, 4)", unit="trial",
          exchange=exch_signflip("participant"), B=4999, seed=1, n_jobs=-1)
boot_ci(m, cluster="participant", terms=["cond"], B=4999, seed=1, n_jobs=-1)
```

See the [tutorial](https://github.com/ricardo-martinez-flores/lmmresample-python/blob/main/docs/tutorial.md) for the full workflow with the public
pupillometry data of the paper, where the results match the R package, and
the [quick start](https://github.com/ricardo-martinez-flores/lmmresample-python/blob/main/docs/quickstart.md) for a short example with simulated
data.

## Functions

| | |
|---|---|
| `lmer()` | Linear mixed model (lme4 syntax), fitted by REML or ML |
| `perm_test()` | Permutation test of a term: relabelling or Freedman-Lane, sequential stopping |
| `perm_maxt()`, `perm_spec()` | Family-wise tests across terms and models (max-t, min-p) |
| `perm_pairwise()` | All pairs of levels of a factor as one family |
| `boot_ci()` | Case or wild cluster bootstrap; expanded, percentile, basic and BCa intervals |
| `perm_calibrate()` | Rejection rates of permutation and Wald tests in your design |
| `diag_acf()`, `diag_timecourse()`, `diag_loso()`, `diag_agreement()` | Diagnostics |
| `exch_within()`, `exch_signflip()`, `exch_free()` | Exchangeability of trials or participants |
| `centred_ns()`, `ns()` | Natural spline bases (as `splines::ns()` in R) |
| `sim_blocks()` | Simulated trial-structured data |

## Relation to the R package

The functions and their arguments follow the R package. The mixed model
fitter is a native implementation of the algorithm of lme4 (Bates et al.,
2015) and reproduces lme4: on the reference models in `tests/reference`,
the REML criterion agrees to 1e-6 and the fixed effects to 1e-4 standard
errors. Given the same permutations or bootstrap resamples, the null
statistics, p-values and interval limits agree with the R package (with
random slopes, to the optimizer tolerance of lme4's refits). Random numbers
differ between the two languages, so results with the same seed differ by
Monte Carlo error.

Fitting is fast: the cross-products of the design are computed once, so each
refit costs a factorization of the size of the random effects. With 404,000
samples (67 participants, 90 trials, 67 samples), a model with random
intercepts and slopes and 20 permutations runs in about 3 s. In the
tutorial, the permutation test of the condition-by-time interaction in
401,263 samples (4999 permutations, random slopes) takes about 4 minutes on
two cores.

## Authors

* Ricardo Martínez-Flores (maintainer), [ORCID 0000-0002-8435-2710](https://orcid.org/0000-0002-8435-2710)
* Hans Supèr, [ORCID 0000-0001-9328-0096](https://orcid.org/0000-0001-9328-0096)

## Citation

If you use lmmresample, please cite:

Martínez-Flores, R., & Supèr, H. (2026). lmmresample: Resampling inference
for mixed models of densely sampled time series (Version 0.1.0) [R
package]. Comprehensive R Archive Network.
https://doi.org/10.32614/CRAN.package.lmmresample

## License

MIT
