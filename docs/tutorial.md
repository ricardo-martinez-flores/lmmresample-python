# Tutorial: pupil responses to targets and distractors

This tutorial analyses the public pupillometry data of the paper that
introduces lmmresample (Martínez-Flores & Supèr, 2026), with the same data
preparation, models and number of resamples as the analysis in R. The
outputs come from running [`tutorial_pupil.py`](tutorial_pupil.py) on a
laptop-class machine with 2 cores; the times shown are for that machine.

For a shorter example with simulated data, see the [quick start](quickstart.md).

## Data

Older adults with mild cognitive impairment performed a visual oddball task
while pupil size was recorded at 33 Hz. Each trial has 67 samples (0-2 s)
of baseline-corrected pupil size. Download
`preprocessed_accepted_trials.csv.gz` from Zenodo
(<https://doi.org/10.5281/zenodo.23160276>); pandas reads it compressed.

```python
import numpy as np
import pandas as pd
from lmmresample import (boot_ci, diag_acf, diag_timecourse, exch_signflip,
                         lmer, perm_test)

raw = pd.read_csv("preprocessed_accepted_trials.csv.gz")
d = pd.DataFrame({
    "participant": raw["participant"].astype(str),
    "trial": raw["participant"].astype(str) + "_" + raw["trial"].astype(str),
    "condition": pd.Categorical(raw["stimulus"],
                                categories=["Distractor", "Target"]),
    "time": np.round(raw["timestamp_ms"]) / 1000,
    "y": raw["pupil_bc"],
}).dropna().reset_index(drop=True)
```

```
67 participants, 5989 trials (1205 targets), 401263 samples; trials per participant: median 103 (range 6-114)
```

Targets and distractors are presented in random order within each
participant, so the condition labels of a participant's trials are
exchangeable under the null hypothesis. All tests below sign-flip the labels
of all trials of a participant at once:

```python
signflip = exch_signflip("participant")
```

## 1. Trial means

The simplest summary is one value per trial: the mean pupil size over the
2 s.

```python
tr = (d.groupby(["participant", "trial", "condition"], observed=True)["y"]
      .mean().rename("mean").reset_index())
m1 = lmer("mean ~ condition + (1 + condition | participant)", tr)
print(m1)
```

```
Linear mixed model fit by REML
Formula: mean ~ condition + (1 + condition | participant)
REML criterion: -12558.8660

Random effects:
 Groups        Name                   Std.Dev.  Corr
 participant   Intercept                0.0330  
               condition[T.Target]      0.0503  -0.46
 Residual                               0.0827

Fixed effects:
                     Estimate  Std. Error   t value
Intercept           -0.027537    0.004244 -6.487940
condition[T.Target]  0.063445    0.006819  9.303533
n = 5989

Wald z test: p = 1.36e-20
```

The permutation test refits the model 4999 times, each time with the
condition labels of the trials swapped (or not) for each participant.
`n_jobs=-1` uses all cores.

```python
perm_test(m1, "condition", unit="trial", exchange=signflip, B=4999, seed=1,
          n_jobs=-1)
```

```
Permutation test for `condition`

Method:    Relabelling
Exchange:  labels of `trial` swapped (sign-flipped) by `participant` (5989 units in 67 blocks)
Statistic: t = 9.304
p-value:   < 0.001 (two-sided)
Resamples: 4999 of 4999 permutations used
(145 s)
```

The bootstrap resamples participants with replacement. BCa and expanded
percentile intervals can be computed from the same replicates:

```python
b1 = boot_ci(m1, cluster="participant", terms=["condition[T.Target]"],
             ci="bca", B=4999, seed=1, n_jobs=-1)
print(b1)
b1.confint("expanded")
```

```
Bootstrap 95% confidence intervals (BCa)

Resampling: case bootstrap of `participant` (67 clusters)

               term  estimate  conf_low  conf_high
condition[T.Target]    0.0634    0.0506     0.0773

Replicates: 4999 of 4999 used

Expanded percentile interval from the same replicates: [0.0499, 0.0774]
(144 s)
```

## 2. Time course

The full time series (401,263 samples) shows when the difference between
targets and distractors unfolds. Time enters through a natural spline
centred to mean zero, so `condition` is the effect at the average of the
time course.

```python
m2 = lmer("y ~ condition * centred_ns(time, 3) + (1 + condition | participant)", d)
```

```
Linear mixed model fit by REML
Formula: y ~ condition * centred_ns(time, 3) + (1 + condition | participant)
REML criterion: -544073.9381

Random effects:
 Groups        Name                   Std.Dev.  Corr
 participant   Intercept                0.0381  
               condition[T.Target]      0.0561  -0.52
 Residual                               0.1227

Fixed effects:
                                            Estimate  Std. Error    t value
Intercept                                  -0.028742    0.004658  -6.170935
condition[T.Target]                         0.064897    0.006882   9.429580
centred_ns(time, 3)[1]                     -0.063601    0.000910 -69.896002
centred_ns(time, 3)[2]                     -0.060434    0.001832 -32.990154
centred_ns(time, 3)[3]                     -0.044782    0.000745 -60.077664
condition[T.Target]:centred_ns(time, 3)[1]  0.151380    0.002029  74.623688
condition[T.Target]:centred_ns(time, 3)[2]  0.112029    0.004084  27.431338
condition[T.Target]:centred_ns(time, 3)[3]  0.086123    0.001662  51.825250
n = 401263
(0.3 s)
```

### Diagnostics

Consecutive samples are almost perfectly correlated, so the 401,263 samples
carry far less information than Wald tests assume:

```python
diag_acf(m2, series="trial", time="time")
```

```
Residual autocorrelation within series (5989 series, median length 67)

AR(1) coefficient: 0.959 (corrected for short-series bias; raw lag-1 mean 0.951)

 lag    acf  lower  upper
   1  0.951  0.918  0.979
   2  0.863  0.772  0.940
   3  0.749  0.583  0.890
   4  0.627  0.384  0.835
   5  0.510  0.201  0.778
   6  0.406  0.045  0.717
   ...
```

The spline captures the time course; a model with a constant condition
effect does not (systematic residuals over time):

```python
diag_timecourse(m2, time="time", by="condition", cluster="participant")
m_const = lmer("y ~ condition + (1 + condition | participant)", d)
diag_timecourse(m_const, time="time", by="condition", cluster="participant")
```

```
Spline model:
Mean residual over time

  Distractor: max |mean residual| = 0.06 SD; max |z| = 1.31
  Target: max |mean residual| = 0.08 SD; max |z| = 1.82

Bonferroni threshold |z| = 3.34: no systematic misfit

Constant-effect model:
Mean residual over time

  Distractor: max |mean residual| = 0.24 SD; max |z| = 7.85
  Target: max |mean residual| = 0.29 SD; max |z| = 5.85

Bonferroni threshold |z| = 3.34: MISFIT
```

### Condition by time interaction

The Wald chi-square treats the samples as almost independent. The
permutation test refits the model to data in which the residuals of the
model without the interaction are sign-flipped by participant
(Freedman-Lane):

```python
perm_test(m2, "condition:centred_ns(time, 3)", unit="trial",
          exchange=signflip, B=4999, seed=1, n_jobs=-1)
```

```
Wald chi-square(3) = 9208.2, p = 0.0e+00
Permutation test for `condition:centred_ns(time, 3)` (3 coefficients)

Method:    Freedman-Lane residual permutation
Exchange:  labels of `trial` swapped (sign-flipped) by `participant` (5989 units in 67 blocks)
Statistic: chi2(3) = 9208.174
p-value:   < 0.001
Resamples: 4999 of 4999 permutations used
(252 s)
```

The effect is large enough that both tests reject; with 4999 permutations
the smallest attainable p-value is 1/5000 = 0.0002. The paper shows designs
in which they disagree, such as the interaction of cohort, condition and
time, where Wald tests give p < 0.001 and the permutation test p = 0.91.

## Comparison with the R package

The same analysis with the R package (Martínez-Flores & Supèr, 2026):

| | R | Python |
|---|---|---|
| Target - Distractor, trial means | 0.0634 | 0.0634 |
| Wald p, model with random slopes | 1.36e-20 | 1.36e-20 |
| Permutation p (B = 4999) | 0.0002 | < 0.001 (0.0002) |
| BCa interval | [0.0507, 0.0776] | [0.0506, 0.0773] |
| Expanded percentile interval | [0.0500, 0.0776] | [0.0499, 0.0774] |
| AR(1), corrected / raw | 0.959 / 0.952 | 0.959 / 0.951 |
| Time course, spline model | no misfit | no misfit |
| Time course, constant effect | misfit | misfit |
| Condition x time, permutation p | 0.0002 | < 0.001 (0.0002) |

Point estimates and Wald tests are identical; the bootstrap limits differ in
the fourth decimal because the random resamples differ between the two
languages (Monte Carlo error).
