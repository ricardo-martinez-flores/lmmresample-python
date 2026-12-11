import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from lmmresample import lmer

ref = json.loads((Path(__file__).parent / "reference" / "reference.json").read_text())
for name, r in ref.items():
    d = pd.read_csv(Path(__file__).parent / "reference" / f"{name}.csv")
    t0 = time.time()
    m = lmer(r["formula"], d, reml=r["REML"])
    dt = time.time() - t0
    b = np.array(r["beta"]); se = np.array(r["se"])
    print(f"{name:12s} crit {m.criterion - r['criterion']:+.2e}  "
          f"max|dbeta|/se {np.max(np.abs(m.beta - b) / se):.1e}  "
          f"max|dse|/se {np.max(np.abs(m.se.values - se) / se):.1e}  "
          f"dsigma {m.sigma - r['sigma']:+.1e}  theta py {np.round(m.theta, 5)} R {np.round(r['theta'], 5)}  "
          f"sing {m.singular}/{r['singular']}  {dt*1000:.0f} ms  evals {m.n_evals}")
