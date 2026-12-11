# Tutorial: inference for a pupil-like time course

This tutorial follows the workflow of the R package: fit the model, check
its fit and the dependence in the data, then replace Wald inference with
permutation tests and bootstrap intervals. The outputs below come from
running [`tutorial.py`](tutorial.py). Use `B=4999` in real analyses; here
`B=999` keeps the example quick (about 40 s on two cores).

## 1. Data

`sim_blocks()` simulates 20 participants with 20 trials of 50 samples
(25 Hz), a condition effect that rises from 0.8 s, and strongly
autocorrelated residuals within trials (AR(1) = 0.95), as in pupil data.

```python
import numpy as np
from lmmresample import (boot_ci, diag_acf, diag_timecourse, exch_signflip,
                         lmer, perm_test, sim_blocks)

d = sim_blocks("within", n_participants=20, n_trials=20, n_time=50,
               sampling_rate=25, effect_condition=0.3, effect_onset=0.8,
               ar1=0.95, seed=1)
d["cond"] = np.where(d["condition"] == "B", 0.5, -0.5)
```

## 2. Model

The condition is coded -0.5/0.5 and time enters through a centred natural
spline, so that `cond` is the condition effect at the average of the time
course and can be tested while the interaction is in the model.

```python
m = lmer("y ~ cond * centred_ns(time, 4) + (1 + cond | participant)", d)
print(m)
```

```
Linear mixed model fit by REML
Formula: y ~ cond * centred_ns(time, 4) + (1 + cond | participant)
REML criterion: 61164.3544

Random effects:
 Groups        Name                   Std.Dev.  Corr
 participant   Intercept                0.6368  
               cond                     0.3245  -0.01
 Residual                               1.1108

Fixed effects:
                             Estimate  Std. Error    t value
Intercept                    0.692116    0.142608   4.853267
cond                         0.100933    0.074250   1.359359
centred_ns(time, 4)[1]       1.464816    0.038972  37.585938
centred_ns(time, 4)[2]       0.765700    0.038363  19.959270
centred_ns(time, 4)[3]       1.288511    0.076148  16.921209
centred_ns(time, 4)[4]       0.283219    0.035583   7.959286
cond:centred_ns(time, 4)[1]  0.229410    0.077945   2.943235
cond:centred_ns(time, 4)[2]  0.194476    0.076726   2.534671
cond:centred_ns(time, 4)[3] -0.091443    0.152295  -0.600430
cond:centred_ns(time, 4)[4]  0.369048    0.071167   5.185671
n = 20000
```

## 3. Diagnostics

The residuals of consecutive samples are strongly correlated, so Wald tests,
which treat the 20,000 samples as nearly independent, overstate the
evidence.

```python
print(diag_acf(m, series="trial", time="time"))
```

```
Residual autocorrelation within series (400 series, median length 50)

AR(1) coefficient: 0.950 (corrected for short-series bias; raw lag-1 mean 0.832)
```

The time course is well captured (no systematic mean residual):

```python
print(diag_timecourse(m, time="time", by="condition", cluster="participant"))
```

```
Mean residual over time

  A: max |mean residual| = 0.11 SD; max |z| = 2.30
  B: max |mean residual| = 0.07 SD; max |z| = 2.56

Bonferroni threshold |z| = 3.48: no systematic misfit
```

## 4. Permutation tests

The condition-by-time interaction is tested by sign-flipping the condition
labels of each participant's trials, with the residuals of the model without
the interaction (Freedman-Lane). `n_jobs=-1` uses all cores.

```python
res = perm_test(m, "cond:centred_ns(time, 4)", unit="trial",
                exchange=exch_signflip("participant"), B=999, seed=1, n_jobs=-1)
print(res)
```

```
Permutation test for `cond:centred_ns(time, 4)` (4 coefficients)

Method:    Freedman-Lane residual permutation
Exchange:  labels of `trial` swapped (sign-flipped) by `participant` (400 units in 20 blocks)
Statistic: chi2(4) = 68.709
p-value:   = 0.007
Resamples: 999 of 999 permutations used
```

A Wald chi-square of 68.7 on 4 degrees of freedom would give a p-value of
about 1e-14; the permutation test, which respects the dependence within
trials, gives p = 0.007.

With `sequential=10` the test stops as soon as 10 permuted statistics are as
extreme as the observed one (Besag & Clifford, 1991): a clearly
non-significant term needs a few dozen refits instead of all of them.

```python
res2 = perm_test(m, "cond", unit="trial", exchange=exch_signflip("participant"),
                 B=999, seed=1, n_jobs=-1, sequential=10)
print(res2)
```

```
Permutation test for `cond`

Method:    Freedman-Lane residual permutation
Exchange:  labels of `trial` swapped (sign-flipped) by `participant` (400 units in 20 blocks)
Statistic: t = 1.359
p-value:   = 0.270 (two-sided)
Resamples: 37 of 37 permutations used (stopped early after 10 exceedances; maximum 999)
```

## 5. Bootstrap confidence interval

Participants are resampled with replacement; the expanded percentile
interval corrects the undercoverage of the percentile interval with few
clusters. The last line is the Monte Carlo error of the limits.

```python
print(boot_ci(m, cluster="participant", terms=["cond"], B=999, seed=1, n_jobs=-1))
```

```
Bootstrap 95% confidence intervals (expanded percentile)

Resampling: case bootstrap of `participant` (20 clusters)

term  estimate  conf_low  conf_high
cond    0.1009   -0.0761     0.2434

Replicates: 999 of 999 used
Monte Carlo error of the limits: up to 3.6% of the interval width
```

## 6. More

* `perm_maxt()` and `perm_spec()`: family-wise error control across terms
  and models (max-t or min-p).
* `perm_test(..., method="relabel", covariates="age + sex")`: a
  participant-level variable (e.g. a biomarker) and its interactions, with
  covariates by the Smith procedure.
* `perm_pairwise()`: all pairs of levels of a factor as one family.
* `perm_calibrate()`: rejection rates of the permutation and Wald tests in
  your own design.
* `diag_loso()`, `diag_agreement()`: influence of each participant and
  agreement with participant means.
