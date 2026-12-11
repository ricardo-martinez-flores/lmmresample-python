# Tutorial script: the outputs in docs/tutorial.md come from running this file.
import warnings
import numpy as np
from lmmresample import (boot_ci, centred_ns, diag_acf, diag_timecourse, exch_signflip,
                         lmer, perm_maxt, perm_spec, perm_test, sim_blocks)

warnings.simplefilter("ignore")
d = sim_blocks("within", n_participants=20, n_trials=20, n_time=50, sampling_rate=25,
               effect_condition=0.3, effect_onset=0.8, ar1=0.95, seed=1)
d["cond"] = np.where(d["condition"] == "B", 0.5, -0.5)
print(d.head())

m = lmer("y ~ cond * centred_ns(time, 4) + (1 + cond | participant)", d)
print(m)

print(diag_acf(m, series="trial", time="time"))
print(diag_timecourse(m, time="time", by="condition", cluster="participant"))

res = perm_test(m, "cond:centred_ns(time, 4)", unit="trial",
                exchange=exch_signflip("participant"), B=999, seed=1, n_jobs=-1)
print(res)
res2 = perm_test(m, "cond", unit="trial", exchange=exch_signflip("participant"),
                 B=999, seed=1, n_jobs=-1, sequential=10)
print(res2)

bt = boot_ci(m, cluster="participant", terms=["cond"], B=999, seed=1, n_jobs=-1)
print(bt)

m_peak = lmer("peak ~ cond + (1 | participant)",
              sim_blocks("within", level="trial", n_participants=20, n_trials=20,
                         effect_condition=0.3, seed=1).assign(
                  cond=lambda x: np.where(x["condition"] == "B", 0.5, -0.5)))
