# Tutorial with the public pupillometry data of the paper (Zenodo,
# https://doi.org/10.5281/zenodo.23160276). The outputs in docs/tutorial.md
# come from running this file:
#   python docs/tutorial_pupil.py path/to/preprocessed_accepted_trials.csv.gz
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from lmmresample import (boot_ci, diag_acf, diag_timecourse, exch_signflip, lmer,
                         perm_test)

warnings.simplefilter("ignore")
path = sys.argv[1] if len(sys.argv) > 1 else "preprocessed_accepted_trials.csv.gz"


def section(title):
    print(f"\n##### {title}", flush=True)


# ---- Data: one row per sample (33 Hz), baseline-corrected pupil size
section("data")
raw = pd.read_csv(path)
d = pd.DataFrame({
    "participant": raw["participant"].astype(str),
    "trial": raw["participant"].astype(str) + "_" + raw["trial"].astype(str),
    "condition": pd.Categorical(raw["stimulus"], categories=["Distractor", "Target"]),
    "time": np.round(raw["timestamp_ms"]) / 1000,
    "y": raw["pupil_bc"],
}).dropna().reset_index(drop=True)
n_trials = d.groupby("participant")["trial"].nunique()
print(f"{d['participant'].nunique()} participants, {d['trial'].nunique()} trials "
      f"({(d.groupby('trial')['condition'].first() == 'Target').sum()} targets), "
      f"{len(d)} samples; trials per participant: median {n_trials.median():.0f} "
      f"(range {n_trials.min()}-{n_trials.max()})")
signflip = exch_signflip("participant")
signflip_desc = signflip

# ---- A. Trial means
section("trial model")
tr = (d.groupby(["participant", "trial", "condition"], observed=True)["y"].mean()
      .rename("mean").reset_index())
m1 = lmer("mean ~ condition + (1 + condition | participant)", tr)
print(m1)
cf = "condition[T.Target]"
print(f"\nWald z test: p = {2 * stats.norm.sf(abs(m1.tvalues[cf])):.2e}")

section("trial perm")
t0 = time.time()
p1 = perm_test(m1, "condition", unit="trial", exchange=signflip, B=4999, seed=1,
               n_jobs=-1)
print(p1)
print(f"({time.time() - t0:.0f} s)")

section("trial boot")
t0 = time.time()
b1 = boot_ci(m1, cluster="participant", terms=[cf], ci="bca", B=4999, seed=1,
             n_jobs=-1)
print(b1)
ex = b1.confint("expanded").iloc[0]
print(f"\nExpanded percentile interval from the same replicates: "
      f"[{ex.conf_low:.4f}, {ex.conf_high:.4f}]")
print(f"({time.time() - t0:.0f} s)")

# ---- B. Time course
section("timecourse model")
t0 = time.time()
m2 = lmer("y ~ condition * centred_ns(time, 3) + (1 + condition | participant)", d)
print(m2)
print(f"({time.time() - t0:.1f} s)")

section("acf")
print(diag_acf(m2, series="trial", time="time"))

section("misfit")
print("Spline model:")
print(diag_timecourse(m2, time="time", by="condition", cluster="participant"))
m_const = lmer("y ~ condition + (1 + condition | participant)", d)
print("\nConstant-effect model:")
print(diag_timecourse(m_const, time="time", by="condition", cluster="participant"))

section("timecourse perm")
term = "condition:centred_ns(time, 3)"
coefs = [c for c in m2.design.x_names if c.startswith("condition[T.Target]:")]
print(f"Wald chi-square({len(coefs)}) = {m2.wald_chi2(coefs):.1f}, "
      f"p = {stats.chi2.sf(m2.wald_chi2(coefs), len(coefs)):.1e}")
t0 = time.time()
p2 = perm_test(m2, term, unit="trial", exchange=signflip, B=4999, seed=1, n_jobs=-1)
print(p2)
print(f"({time.time() - t0:.0f} s)")
